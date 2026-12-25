"""A site's work sharded across map tasks and pooled by a judge (tests/map_judge.py), on payloads of its own:
check 1's draws are tested beside the gate (tests/test_reference_error.py)."""

import json

import pytest
from check1_wire import DRAWS, LATER, POOL, RECORDS, STAGES
from map_judge import LaterUnits, PoolRefused, drawing, pooled_units, record_units, sharded


def recorded(monkeypatch, tmp_path, ranges, label="units"):
    """`label`'s units recorded by one map task a range, each unit's payload its own number squared."""
    for start, stop in ranges:
        monkeypatch.setenv(DRAWS, f"{start}:{stop}")
        monkeypatch.setenv(RECORDS, str(tmp_path / f"task {start}"))
        assert record_units(label, lambda first, last: [unit * unit for unit in range(first, last)])
    monkeypatch.delenv(DRAWS)
    monkeypatch.delenv(RECORDS)
    monkeypatch.setenv(POOL, str(tmp_path))


def test_a_judge_pools_every_map_tasks_units_in_order_once(monkeypatch, tmp_path):
    recorded(monkeypatch, tmp_path, [(4, 9), (0, 4), (4, 9)])
    pieces = pooled_units("units", 9)
    assert [(start, stop) for start, stop, _ in pieces] == [(0, 4), (4, 9)]
    assert [square for _, _, payload in pieces for square in payload] == [unit * unit for unit in range(9)]


def test_a_judge_reads_each_unit_once_from_a_cells_own_tasks_and_its_sites_later_wave(monkeypatch, tmp_path):
    """A cell's own map task drawing a later wave in one range (tools/armada/planning.py's `cell_entries`)
    beside the site's later wave over the same units cut finer: the judge reads from each unit it holds on the
    longest range starting there, each unit once. Ranges that hold units past those read only in part, with
    none starting where they end, refuse the pool, as a gap does."""
    recorded(monkeypatch, tmp_path / "both", [(0, 4), (4, 9), (4, 6), (6, 9)])
    pieces = pooled_units("units", 9)
    assert [(start, stop) for start, stop, _ in pieces] == [(0, 4), (4, 9)]
    assert [square for _, _, payload in pieces for square in payload] == [unit * unit for unit in range(9)]
    for ranges in ([(0, 4), (2, 9)], [(0, 4), (5, 9)]):
        recorded(monkeypatch, tmp_path / str(ranges), ranges)
        with pytest.raises(PoolRefused):
            pooled_units("units", 9)


def test_a_sharded_sites_judge_short_of_its_units_asks_its_later_map_tasks_for_them(monkeypatch, tmp_path):
    """A sharded site's judge whose pool holds fewer units than the site's (its site drawn whole to its
    check-1 cells' lowest stop, train 1642's fit beside a cell's last declared seed) asks its later map
    tasks for the rest (`ask_later`: its row red until it judges again over them); with no ask to write,
    refused."""
    recorded(monkeypatch, tmp_path / "pool", [(0, 4)])
    monkeypatch.setenv(LATER, str(tmp_path / "later.json"))
    with pytest.raises(LaterUnits):
        sharded("units", lambda first, last: list(range(first, last)), 9)
    [asked] = [json.loads(line) for line in (tmp_path / "later.json").read_text().splitlines()]
    assert (asked["from"], asked["to"]) == (4, 9)
    monkeypatch.delenv(LATER)
    with pytest.raises(PoolRefused):
        sharded("units", lambda first, last: list(range(first, last)), 9)
    # Over them all it judges, and says how many it took, which the next plan draws at once.
    recorded(monkeypatch, tmp_path / "whole", [(0, 4), (4, 9)])
    monkeypatch.setenv(STAGES, str(tmp_path / "stages.jsonl"))
    assert [square for found in sharded("units", lambda first, last: [], 9) for square in found] == [
        unit * unit for unit in range(9)]
    [said] = [json.loads(line) for line in (tmp_path / "stages.jsonl").read_text().splitlines()]
    assert (said["label"], said["look"]) == ("units", 9) and "::test_a_sharded_sites_judge" in said["site"]


def test_outside_a_map_task_or_a_judge_nothing_is_recorded_or_pooled(monkeypatch, tmp_path):
    for name in (DRAWS, RECORDS, POOL):
        monkeypatch.delenv(name, raising=False)
    assert not record_units("units", lambda first, last: [])
    assert pooled_units("units", 9) is None
    assert not drawing()
    assert not list(tmp_path.iterdir())


def test_a_map_task_draws_and_a_judge_does_not(monkeypatch, tmp_path):
    """Only a map task (DRAWS) is drawing, so a site leaves its judge-only work to the judge (POOL)."""
    monkeypatch.setenv(DRAWS, "0:2")
    assert drawing()
    monkeypatch.delenv(DRAWS)
    monkeypatch.setenv(POOL, str(tmp_path))
    assert not drawing()


