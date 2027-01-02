"""A checkpoint step read off its directory's files alone, before any process opens a checkpointer or reads a
device: its custom metadata, the inference declaration it records, the frozen store entries it records and
the timing its loop memory's tables were stored at. What a publish (`dew.io.publish`) and a saved run's
record read before a pool is joined (`dew.config.RunConfig.load`)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

from etils import epath

from dew._coordination import agreed_from_process_zero
from dew._records import JSON, json_value, listed, record, text
from dew.checkpoints._payloads import MODEL, ONE_ITEM, _frozen_held, _held_payloads
from dew.checkpoints._step_records import step_header, unfinished

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints

FROZEN_STORE = "frozen"
"""The directory beside the steps that holds every variables collection but
`params` once, the run's and each DiLoCo group's (`_variable_trees`), under the
digest of its content (`_digest`). A step records
each collection's digest and holds `params` and the optimizer state itself,
so weights no step moves (a LoRA run's frozen base, a pipeline's towers) are
written once a run, and a collection a step does move (batch statistics) is
written again only when it changes. A digest no kept step records is
deleted. The step names it relative to the run directory, so a copied run
still restores."""


def frozen_swept(checkpoints: Checkpoints, recorded: set[str]) -> set[str]:
    """The collections the checkpoints' `FROZEN_STORE` holds once process 0 has deleted each that neither
    the save being made (`recorded`), a save in flight nor a kept step references, and each a killed process
    left unfinished, which is stored anew: swept and listed by process 0 alone, every process told what
    stands in one agreement (`agreed_from_process_zero`), so a deletion or listing that fails there fails the
    save on every process alike, a storage fault the run goes on past (the review of row 21655's fix: process
    0's failing sweep left its peers waiting on its listing)."""
    root = epath.Path(checkpoints.directory) / FROZEN_STORE

    def swept() -> JSON:
        if not root.exists():
            return []
        referenced = {*recorded, *checkpoints._frozen_pending}
        for kept in checkpoints.kept():
            frozen = _frozen_held(checkpoints._custom(kept.step).get('frozen') or {},
                                  checkpoints._payloads(kept.step))
            referenced.update(value for values in frozen.values() for value in values.values())
        for path in root.iterdir():
            if path.name not in referenced or unfinished(path):
                path.rmtree()
        return [path.name for path in root.iterdir()]

    return set(listed(agreed_from_process_zero("the frozen store swept", swept), "the frozen store",
                      read=text, what="a list of collections"))


def _step_custom(step_directory: str) -> Mapping[str, object] | None:
    header = step_header(epath.Path(step_directory))
    return None if header is None else header.custom_metadata or {}


def step_artifact(step_directory: str) -> JSON:
    """The inference declaration the step at `step_directory` records (`Checkpoints.artifact`,
    `_step_custom`); None where it records none, holds no model (kept for its profiles alone) or is no
    Orbax step."""
    custom = _step_custom(step_directory)
    if custom is None or not {MODEL, ONE_ITEM} & set(_held_payloads(step_directory)):
        return None
    return json_value(custom.get("artifact"), "artifact")


def frozen_entries(step_directory: str) -> list[str]:
    """The `FROZEN_STORE` entries the step at `step_directory` records (`_step_custom`) of the items it holds
    (`_frozen_held`), relative to its run directory, which `dew.io.publish` carries beside it; none for a
    directory that is no Orbax step."""
    custom = _step_custom(step_directory)
    frozen = {} if custom is None else _frozen_held(record(custom.get("frozen") or {}, "frozen"),
                                                    _held_payloads(step_directory))
    digests = {text(digest, "frozen digest") for names in frozen.values()
               for digest in record(names, "frozen").values()}
    return [f"{FROZEN_STORE}/{digest}" for digest in sorted(digests)]


def score_entries(step_directory: str) -> list[str]:
    """The scores published for the save at `step_directory` (`Checkpoints.scored`), relative to its run
    directory, which `dew.io.publish` carries beside it; none where none are, or for another save of its
    step."""
    from dew.checkpoints._published import SCORES, published_for

    path = epath.Path(step_directory)
    custom = _step_custom(step_directory) if path.name.isdigit() else None
    scores = None if custom is None else published_for(str(path.parent), int(path.name))
    save = None if custom is None else custom.get("save")
    return [f"{SCORES}/{path.name}.json"] if scores is not None and save == scores.get("save") else []


def stored_memory_timing(step_directory: str, run_directory: str) -> str:
    """The timing a step's looped memory ran at, as the names its tables are stored under say
    (`dew.nn.pass_rules.ResidualReads.memory_timing`; row 17554): 'writer' where a leaf of a `loop_memory`
    collection of the step's model trees (its `MODEL` or `ONE_ITEM` item, or the step itself) or of a frozen
    collection it records (`frozen_entries`, in the store of `run_directory`, the run's persistent one, which
    a local copy's frozen collections lie in too) bears a name an earlier Dew gave a writer's tables
    (`legacy_named`), else 'reader'. What a record written before the timing was recorded reads its memory's
    timing by (`dew._records.with_record_memory_timing`, `Checkpoints.memory_timing`); read off the
    files alone, no array or device touched."""
    from dew.nn.pass_rules import MEMORY, legacy_named

    def key(entry: JSON, name: str) -> str:
        return text(record(entry, name).get("key"), name)

    step = epath.Path(step_directory)
    trees = [step / payload / "_METADATA" for payload in (MODEL, ONE_ITEM)] + [step / "_METADATA"]
    trees += [epath.Path(run_directory) / entry / "_METADATA" for entry in frozen_entries(step_directory)]
    for tree in trees:
        if not tree.exists():
            continue
        held = record(json.loads(tree.read_text()), "tree metadata")
        for leaf in record(held.get("tree_metadata", {}), "tree metadata leaves").values():
            path = listed(record(leaf, "tree leaf").get("key_metadata", []), "tree leaf keys", read=key,
                          what="a list of tree keys")
            if MEMORY in path[:-1] and legacy_named(path[-1]):
                return "writer"
    return "reader"
