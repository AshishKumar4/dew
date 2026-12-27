"""CI's GPU lane (tools/armada/ci.py `gpu-lane`): each test file in a process of its own, admitted on the
GPU memory its runs measured, and tools/armada/gpu_holds.py, what a lane needs to run a file."""

import itertools
import json
import os
from pathlib import Path

import pytest
import tier_wire
from armada_support import LANE_TEST, cached, fetcher, gpu_lane_at, interpreter, loaded, written


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def test_a_lanes_prepare_runs_each_process_on_the_cpu_under_its_word_and_its_units_name(ci, tmp_path,
                                                                                      monkeypatch):
    """Each process of a lane's file prepares apart, a user's under its flags, on the CPU alone and under the
    prepare's word and its unit's name, and keeps no record; one the prepare leaves no time never starts, its
    row saying so."""
    file = "tests/test_gpu_vae.py"
    written(tmp_path, {"conftest.py": (
        "import os, pytest\ndef pytest_configure(config):\n"
        "    for mark in ('gpu', 'users_process', 'generations', 'prepares'):\n"
        "        config.addinivalue_line('markers', mark)\n"
        "def pytest_runtest_setup(item):\n"
        "    users = os.environ.get('DEW_TEST_USERS_ARITHMETIC') == '1'\n"
        "    if users != (item.get_closest_marker('users_process') is not None):\n"
        "        pytest.skip('runs in the other process')\n"), "test_gpu_vae.py": (
        "import os, pytest\npytestmark = pytest.mark.gpu\n"
        "def said(name):\n    with open('prepared.log', 'a') as log:\n"
        f"        log.write(' '.join([name, os.environ['JAX_PLATFORMS'], os.environ['{tier_wire.PREPARE}'],\n"
        f"                            os.environ['{tier_wire.UNIT}']]) + chr(10))\n"
        "@pytest.mark.generations('sm90', beside=True)\ndef test_decodes():\n    said('test_decodes')\n"
        "@pytest.mark.prepares\n"
        "@pytest.mark.users_process\ndef test_as_a_user():\n    said('test_as_a_user')\n")})
    interpreter(tmp_path, "3.12")
    monkeypatch.setattr(ci.session, "fetch_fixtures", lambda *_: None)
    # The caller's own pytest selection and installed plugins must not decide which
    # processes the lane starts. The task will run all its tests under its own selection.
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k as_a_user")
    monkeypatch.setenv("DEW_TEST_USERS_ARITHMETIC", "1")
    out = tmp_path / "verdict.json"
    assert ci.gpu_prepared("3.12", [file], out, processes=2, deadline=600.0) == 0
    units = [file, f"{file}#@users"]
    assert sorted((tmp_path / "prepared.log").read_text().splitlines()) == [
        f"test_as_a_user cpu 1 {units[1]}", f"test_decodes cpu 1 {units[0]}"]
    assert [row["name"] for row in json.loads(out.read_text())["rows"]] == [f"3.12:{unit}" for unit in units]
    # Only the decode test also runs on Hopper. Its deadline must never leave a stale user's row.
    monkeypatch.setenv(ci.TIER_GPU, "sm90x2")
    assert ci.gpu_prepared("3.12", [file], out, processes=2, deadline=5.0) == 1
    [late] = json.loads(out.read_text())["rows"]
    assert (late["name"], late["kind"]) == (f"3.12:{file}", ci.grading.STALE)
    assert len((tmp_path / "prepared.log").read_text().splitlines()) == 2

    # On the A10 each half needs just one process. Both use the whole file's cut, before
    # separating the arithmetic modes.
    monkeypatch.setenv(ci.TIER_GPU, "any")
    monkeypatch.setenv("PYTEST_PLUGINS", "a_plugin_outside_the_lane")
    record = tmp_path / "weights.json"
    _, marked = ci.marked("3.12")
    assert marked[file]["sm90x2"] == {"nodes": [f"{file}::test_decodes"], "setups": 1, "prepared": False}
    native = marked[file]["any"]
    assert native["prepared"]
    record.write_text(json.dumps(dict.fromkeys(native["nodes"], 1)))
    monkeypatch.setenv("DEW_SPLIT_DURATIONS", str(record))
    parts = [f"{file}#{i + 1}/{native['setups']}" for i in range(native["setups"])]
    assert ci.gpu_prepared("3.12", parts, out, processes=2, deadline=600.0) == 0
    assert {row["name"] for row in json.loads(out.read_text())["rows"]} == {
        f"3.12:{parts[0]}@users", f"3.12:{parts[1]}"}
    assert sorted((tmp_path / "prepared.log").read_text().splitlines()[2:]) == [
        f"test_as_a_user cpu 1 {parts[0]}@users", f"test_decodes cpu 1 {parts[1]}"]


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
    assert ci.lane_units("3.12", []) == {}
    # A reading that was interrupted is no reading: the lane stops, where one that went on would run its files
    # with no second process and leave green rows of tests that ran nowhere (review).
    (tmp_path / "tests/conftest.py").write_text(
        "import pytest\n"
        "def pytest_collection_modifyitems(config, items):\n"
        "    if config.option.collectonly:\n"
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
    cpu = "GenuineIntel-6-106"
    held = {f"NVIDIA-A10-{cpu}": 1, f"NVIDIA-H100-{cpu}": 3, f"NVIDIA-A100-{cpu}": 2, cpu: 4}
    for device, n in held.items():
        row = ci.row(py, file, "1/2")
        objects["/" + ci.record_key(py, row, device)] = json.dumps({"depends": [], "peak": n}).encode()
        objects["/" + ci.record_key(py, ci.row(py, "tests/test_other.py", ""), device)] = b"unrelated"
    expected = 100 * 2**30
    objects["/" + ci.records.need_key(py, ci.row(py, name, ""), f"NVIDIA-H100-{cpu}")] = json.dumps({
        "at": time.time(), "need": expected}).encode()
    assert gpu_holds.holds([name, missing]) == {name: expected}
    lists = [urllib.parse.parse_qs(urllib.parse.urlsplit(s).query) for s in seen if "?list=" in s]
    roots = {f"{ci.CACHE_PREFIX}/{py}/", f"{ci.CACHE_PREFIX}-need/{py}/"}
    assert {q["list"][0] for q in lists if q.get("delimiter") == ["/"]} == roots
    assert all(
        q.get("delimiter") == ["/"] or q["list"][0].endswith((file + "/", missing + "/")) for q in lists
    )
    assert not any("test_other.py" in s for s in seen)
    # A CPU class, where no run measured a GPU, is not asked: its listings alone outlasted a job's submission.
    assert not any(q["list"][0].startswith(f"{root}{cpu}/") for q in lists for root in roots)


def test_a_recut_uses_this_gpus_largest_run_unless_the_whole_file_was_incomplete(
        ci, monkeypatch, cache_worker):
    url, stored, _ = cache_worker
    cached(monkeypatch, url)
    python, held, file = ci.PYTHONS[0], "NVIDIA-A10-GenuineIntel-6-106", "tests/test_a.py"
    monkeypatch.setenv("DEW_SPLIT_DURATIONS", "durations.json")
    gib = 2 ** 30
    cuts = {f"{file}#{group}": (file, group, "") for group in ("1/2", "2/2")}

    def record(group, **values):
        key = ci.record_key(python, ci.row(python, file, group), held)
        stored["/" + key] = json.dumps({"depends": [file], "peak": gib, **values}).encode()

    def reservations():
        runs = ci.lane_measures(python, cuts, held, os.environ["DEW_XLA_CACHE_TOKEN"])
        return [ci.gpu_needs(runs[name], 20 * gib)[1] for name in cuts]

    record("", arena=20 * gib)
    record("1/2", gpu_pools=0, gpu_arena=8 * gib)
    record("2/2", gpu_pools=0, gpu_arena=10 * gib)
    assert reservations() == [10 * gib, 10 * gib]
    record("", depends=None, gpu_pools=0)
    assert reservations() == [20 * gib, 20 * gib]


def test_controller_measured_pool_reaches_the_worker_and_child_hold_serializes_files(
        ci, tmp_path, monkeypatch, cache_worker):
    url, stored, _ = cache_worker
    names = gpu_lane_at(tmp_path, monkeypatch, url, 2)
    interpreter(tmp_path, "3.12")
    fetcher(tmp_path)
    gib = 2 ** 30
    key = ci.record_key("3.12", ci.row("3.12", names[1], ""), ci.run_keys.device_class())
    record = {"key": None, "depends": [names[1]], "peak": gib, "shares": 0, "gpu_pools": 0}
    stored["/" + key] = json.dumps(record).encode()
    # The first file's runs are another GPU class's, its lane borrowing the most of them: a red one of the
    # larger peak, which records no arena, and a green one's arena. Older records, whose pools are their two
    # GPUs' sum, stand on this class and another, and size nothing.
    record = {"key": None, "depends": [names[0]], "peak": gib, "shares": 0}
    older = {"pools": 0, "arena": 20 * gib}
    for held, measured in (
            ("NVIDIA-H100-GenuineIntel-6-106", {"peak": 2 * gib, "gpu_pools": 0, "gpu_arena": None}),
            ("NVIDIA-A100-GenuineIntel-6-106", {"gpu_pools": 0, "gpu_arena": 10 * gib}),
            ("NVIDIA-B200-GenuineIntel-6-106", older), (ci.run_keys.device_class(), older)):
        stored["/" + ci.record_key("3.12", ci.row("3.12", names[0], ""), held)] = json.dumps(
            {**record, **measured}).encode()
    monkeypatch.setenv("DEW_GPU_UNIT_NEEDS", json.dumps({name: [8 * gib, 25 * gib] for name in names}))
    out = tmp_path / "verdict.json"
    assert ci.gpu_lane("3.12", names, out, cache="off", processes=2, deadline=600.0) == 0
    runs = [lane_runs(tmp_path, Path(name).stem)[0] for name in names]
    # The first worker's proved 10-GiB arena exceeds both its 2-GiB live peak and the 8-GiB floor.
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
    and XLA takes a process's fraction of each: a file's share is of the GPU holding less, 40 GiB here, its
    10-GiB arena a quarter of it beside another file, as a run that held 10 GiB on each says. The same file
    alone has the lane's whole share, its pool growing."""
    from types import SimpleNamespace

    import jax

    from tools.armada import followed

    url, stored, _ = cache_worker
    names = gpu_lane_at(tmp_path, monkeypatch, url, 2)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    (tmp_path / "bin/nvidia-smi").write_text(
        "#!/bin/sh\ncase \"$*\" in *memory.total,memory.reserved*) printf '82488, 568\\n41528, 568\\n';; "
        "*memory.total*) printf '82488\\n41528\\n';; *) printf '81920\\n81920\\n';; esac\n")
    interpreter(tmp_path, "3.12")
    fetcher(tmp_path)
    gib = 2 ** 30
    stats = [{"peak_bytes_in_use": used, "peak_pool_bytes": 10 * gib} for used in (gib, gib // 2)]
    devices = [SimpleNamespace(memory_stats=lambda said=said: said) for said in stats]
    monkeypatch.setattr(jax, "local_devices", lambda backend: devices)
    arena, peak = followed.gpu_memory()
    for name in names:
        key = ci.record_key("3.12", ci.row("3.12", name, ""), ci.run_keys.device_class())
        stored["/" + key] = json.dumps({"key": None, "depends": [name], "peak": peak, "shares": 0,
                                        "gpu_pools": 0, "gpu_arena": arena}).encode()
    monkeypatch.setenv("DEW_GPU_UNIT_NEEDS", json.dumps({name: [8 * gib, 15 * gib] for name in names}))
    out = tmp_path / "verdict.json"
    assert ci.gpu_lane("3.12", names, out, cache="off", processes=2, deadline=600.0) == 0
    assert ci.gpu_lane("3.12", names[:1], out, cache="off", processes=2, deadline=600.0) == 0
    beside, alone = lane_runs(tmp_path, Path(names[0]).stem)
    assert float(beside[0]) == 0.25 and beside[-1] == "true"
    assert (alone[0], alone[-1]) == ("0.5", "false")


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
                                 "shares": int(name == "tests/test_spawner.py"), "gpu_pools": 0}).encode()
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
    held = {"depends": [], "peak": 4 * gib, "shares": 2, "gpu_pools": gib}
    assert ci.gpu_needs(held, budget) == (6 * gib, 19 * gib), "6 GiB, twice more for its children, and 1 GiB"
    assert ci.gpu_lane("3.12", [], out, cache="on", processes=4, deadline=600.0) == 0
    assert json.loads(out.read_text()) == {"rows": []}, "an empty lane runs nothing"
    assert len(ran("test_red")) == 2, "a red row is never reused"
    assert ci.gpu_lane("3.12", names, out, cache="on", processes=4, deadline=600.0) == 0
    assert all(len(ran(Path(name).stem)) == 2 for name in names), "the third lane reused the green rows"
    # Their records, of these inputs as the lane keys them, read no backend: none is in the GPU tier.
    assert not set(names) & set(ci.gpu_tier("3.12"))
