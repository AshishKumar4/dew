"""CI's GPU lane (tools/armada/ci.py `gpu-lane`): each test file in a process of its own, admitted on the
GPU memory its runs measured, and tools/armada/gpu_holds.py, what a lane needs to run a file."""

import itertools
import json
import os
from pathlib import Path

import pytest
import tier_wire
from armada_support import LANE_TEST, fetcher, gpu_lane_at, interpreter, loaded, written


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


def lane_runs(root: Path, stem: str) -> list[list[str]]:
    """Each run of `stem`'s `LANE_TEST`, oldest first: its share, start, end and growth."""
    return [path.read_text().split() for path in sorted(root.glob(f"ran-{stem}-*"),
                                                        key=lambda path: path.stat().st_mtime)]


def overlapping(runs: list[list[str]]) -> int:
    """The most of `runs` (`lane_runs`) that ran at one moment."""
    spans = [(float(began), float(ended)) for _, began, ended, _ in runs]
    return max(sum(began <= moment < ended for began, ended in spans) for moment, _ in spans)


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
