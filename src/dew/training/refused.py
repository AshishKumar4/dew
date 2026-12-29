"""A search made before a run's state was placed that found no plan, kept for the next start of its step as a
found plan's rung is (`dew.training.rungs`): each candidate it compiled, by the terms its devices were asked
to hold it by. That start reads them on its own devices and compiles none again (row 20727: a 4B run whose
devices hold no plan of its optimizer state spent 210 s of each warm start on the same five refused steps).
And what one layout's search measured, handed to the next layout's (`carried`)."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from pathlib import Path

from jax.sharding import Mesh

from dew._coordination import from_every_process
from dew._devices import device_memory
from dew._records import JSON, boolean, integer, json_value, listed, record
from dew.training.memory import LiveSet, MemoryMiss, ceiling_headroom, local_devices
from dew.training.planning import PlanRefused, Probe
from dew.training.rungs import keep_rung

_log = logging.getLogger(__name__)

_WHOLE = ("split", "rows", "copies")
_READ = ("temp", "argument", "beside")


def keep_refusal(path: Path | None, key: Mapping[str, JSON], refused: PlanRefused) -> None:
    """Record `refused` for `key` at `path`, where a found plan's rung goes. None is kept of a search begun at
    a record's or a checkpoint's rung (`PlanRefused.recorded_start`), nor of one a candidate's memory was not
    read of, which no later start could judge."""
    if path is None or refused.recorded_start or not refused.probes:
        return
    probes: list[JSON] = []
    for probe in refused.probes:
        if probe.admitted is None:
            return
        probes.append({**{name: getattr(probe, name) for name in (*_WHOLE, *_READ)}, "stopped": probe.stopped,
                       "rung": dict(probe.rung), "admitted": list(probe.admitted)})
    keep_rung(path, key, {"refused": {
        "probes": probes, "candidates": list(refused.candidates), "variants": refused.variants,
        "alone": {str(split): over for split, over in refused.alone.items()}}})


def _probe(value: JSON, devices: list) -> Probe:
    """One kept candidate, short by what `devices` lack of it now; fitting where they lack nothing."""
    held = record(value, "a refused candidate")

    def read(name: str) -> int:
        return integer(held.get(name), f"a refused candidate's {name}")

    resident, beside, temporaries = listed(held.get("admitted"), "a refused candidate's terms", read=integer,
                                           what="three byte counts")
    headroom = ceiling_headroom(devices, resident, beside, temporaries)
    rung = {name: json_value(each, name)
            for name, each in record(held.get("rung"), "a refused candidate's rung").items()}
    stated = {name: None if held.get(name) is None else read(name) for name in _READ}
    return Probe(read("split"), read("rows"), rung, headroom is None or headroom >= 0, headroom,
                 stated["temp"], stated["argument"], beside=stated["beside"], copies=read("copies"),
                 admitted=(resident, beside, temporaries),
                 stopped=boolean(held.get("stopped"), "a refused candidate's stopped"))


def past_refusal(recorded: JSON, mesh: Mesh, source: Path | None, *, unplaced: bool) -> JSON:
    """The rung a search starts from, of what its record holds (`recorded`): itself, or none where that is a
    refusal (`keep_refusal`). The refusal is raised in place of a search made before the state is placed
    (`unplaced`), as the one that found it was, while every candidate it holds still misses on every process's
    devices. One that may fit now, on devices with more room, is searched for afresh, as every placed search
    is, its devices' free bytes its own."""
    kept = record(recorded, "a rung record").get("refused") if isinstance(recorded, Mapping) else None
    if kept is None:
        return recorded
    if not unplaced:
        return None
    held, devices = record(kept, "a kept refusal"), local_devices(mesh)
    probes = [_probe(each, devices) for each in listed(
        held.get("probes"), "a refusal's candidates", read=json_value, what="a list of candidates")]
    if not all(from_every_process(all(not probe.fits for probe in probes))):
        return None
    alone = {int(split): integer(over, "a split's bytes past its devices")
             for split, over in record(held.get("alone"), "a refusal's ruled splits").items()}
    refused = PlanRefused(
        probes, [device_memory(device) for device in devices],
        listed(held.get("candidates"), "a refusal's splits", read=integer, what="a list of splits"),
        boolean(held.get("variants"), "a refusal's variants"), alone=alone)
    _log.warning("an earlier start searched this step and found no plan, from %s; each of the %d candidates "
                 "it compiled misses these devices too: compiling none again", source, len(probes))
    raise refused


def carried(refused: PlanRefused, freed: int) -> dict[tuple[str, int], tuple[Probe, MemoryMiss, LiveSet]]:
    """The candidates of `refused`, another layout's search of the step, that a layout holding up to `freed`
    fewer bytes on each device misses by too, by rung and split, as its own search reads one it compiled: each
    short on every process by more than what may leave its peak with the layout, the bytes it moves away and
    those the update it may move made (`LiveSet.updating`). Every process of a pool calls this together and
    takes the same ones, as each compiles what the others do."""
    found: dict[tuple[str, int], tuple[Probe, MemoryMiss, LiveSet]] = {}
    for probe in refused.probes:
        key = probe.rung_key, probe.split
        if key not in refused.schedules or probe.headroom is None:
            continue
        (missed, live), (resident, beside, temporaries) = refused.schedules[key], probe.admitted or (0, 0, 0)
        updated = live.updating()
        if (headroom := probe.headroom + freed + updated) >= 0:
            continue
        found[key] = (
            dataclasses.replace(probe, headroom=headroom, compile_seconds=0.0, spent={},
                                argument=None if probe.argument is None else probe.argument - freed,
                                admitted=(resident, beside - freed, temporaries - updated)),
            dataclasses.replace(missed, shortfall=missed.shortfall - freed - updated), live)
    common = set.intersection(*({(rung, split) for rung, split in each}
                                for each in from_every_process([[*key] for key in found])))
    return {key: each for key, each in found.items() if key in common}
