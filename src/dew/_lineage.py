"""Releases of a model_type no registered family names, each loaded through the registered family whose
reading of it was verified against the release's own modeling code (its lineage).

A release of a new type is often an existing family's code under a new name: Qwen4-MoE's text config holds
exactly Qwen4-Exp's fields, its weights Qwen4-Exp's names. Whether it also computes what that family
computes is a property of its modeling code, which no config field or tensor shape shows (a gate's sigmoid
swapped for SiLU changes neither), so a load never takes a structural match on trust.
tools/lineage_reference.py settles it on the fleet: in a reference environment at the transformers commit
holding the release's class, it reads the release's config through each registered family, admits a
field the family does not read only where the release's own code reads it nowhere either, maps every name
of its weight index through the family's tables, and runs tier 2's shrunken probe (`dew.interop.verify`),
the release's class against Dew's load through the family, forward and backward in float64. A release
that passes is written to lineage.json, generated and rechecked in CI, never edited by hand.

At load, a release whose model_type the file names is read through its candidate family exactly where its
config is one a verified release states (`exact`: every value, the `auto_map` naming a repository's own
code among them, how it is stored and which library wrote it aside), as a copy of a verified release
saved by Dew is, which writes its config as published; any other release of that type, its code or its
settings unverified, is refused, naming the candidate and the command that verifies it (`unverified`).
A config's `auto_map` names its code's modules, not what they compute: a release running code of its own
is admitted only where that code, read where the release keeps it, is the code its verification read
(`verified_code`, `Lineage.code`), so a revision changing its code alone, its config and weights as they
were, is refused as unverified. A release of a type the file does not name loads as before: through a
registered family, tier 2 or tier 3.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

_log = logging.getLogger(__name__)

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]
"""A config.json's value, as `json` reads one: what `structure` and `exact` digest."""

VERIFIED = Path(__file__).with_name("lineage.json")
"""The verified releases (`Lineage`), written by tools/lineage_reference.py alone. This module imports
nothing of Dew's, so the lowest tables (`dew._model_types.wrapper`) read it."""

FILE = "DEW_LINEAGE"
"""The environment variable naming another file of verified releases in place of `VERIFIED`: a test's own,
and tools/lineage_reference.py's candidate under verification, whose configs are `ANY` (its probe's
shrunken configs are the release's type at other sizes and defaults), which `VERIFIED` never holds."""

ANY = "*"
"""A candidate's configs while tools/lineage_reference.py verifies it: every config of its types."""

COMMAND = "python tools/lineage_reference.py {repo} --transformers <commit holding its class>"
"""The command that verifies a release's lineage, run on the fleet (tools/lineage_reference.py)."""

_STORAGE = frozenset({"quantization_config", "transformers_version", "torch_dtype", "dtype", "_name_or_path"})
"""Fields that say how a release is stored or which library wrote it, not what it computes: a release's
FP8 sibling shares its verdict (Qwen4-35B-A3B-FP8's with Qwen4-35B-A3B's). A repository's own code
(`auto_map`) is what it computes, and counts."""


@dataclass(frozen=True)
class Lineage:
    """One verified release: its model types (the wrapper's and its language model's), the
    registered family types that read it (`candidate`, `candidate_text`), the transformers commit whose
    class for it was the reference, the digests of its structure and its text config's (`structure`, its
    sizes aside), its config and text config at the commit verified (`configs`, `exact`: the configs a load
    admits), the fields the family does not read and the release's code reads nowhere
    (`unread`, admitted and named in the load's record), the digest of the probe's evidence, a warning its
    load logs once where the release states a behaviour its reference does not compute (`warning`), and
    each of the wrapper's other sections whose own type the release states (`vision_config`'s) with the
    candidate's type for it (`sections`, as `section_types` names them)."""

    model_type: str
    text_model_type: str | None
    candidate: str
    candidate_text: str | None
    transformers: str
    structure: str
    text_structure: str | None = None
    configs: tuple[str, ...] = ()
    unread: tuple[str, ...] = ()
    evidence: str = ""
    repos: tuple[str, ...] = ()
    warning: str | None = None
    sections: tuple[tuple[str, str], ...] = ()
    revision: str | None = None
    """The Hub commit of the release (`repos`') whose every read the verification took."""
    code: tuple[str, ...] = ()
    """The digests of the release's own code at that commit (`code_digest` of the modules its config's
    `auto_map` names), which a load of a config naming code of its own matches (`verified_code`); none for
    a release run by transformers' own class at `transformers`."""

    def record(self) -> Mapping[str, object]:
        """What a load records of its lineage: tier 2, the family it was read through, the reference's
        transformers commit, the fields its family left unread, and the probe's evidence."""
        return {"tier": 2, "lineage": self.candidate, "model_type": self.model_type,
                "transformers": self.transformers, "unread": list(self.unread), "evidence": self.evidence}


def entries() -> tuple[Lineage, ...]:
    """Every verified release structure in lineage.json, or the file `FILE` names; none where it holds
    none."""
    return _read(Path(os.environ.get(FILE) or VERIFIED))


@functools.cache
def _read(path: Path) -> tuple[Lineage, ...]:
    if not path.is_file():
        return ()
    listed = ("unread", "repos", "configs", "code")
    held = tuple(Lineage(**{**entry, **{key: tuple(entry.get(key, ())) for key in listed},
                            "sections": tuple(sorted(entry.get("sections", {}).items()))})
                 for entry in json.loads(path.read_text())["releases"])
    if path == VERIFIED and any(ANY in entry.configs for entry in held):
        raise ValueError(f"{path} holds a candidate under verification ({ANY!r}); it records verified ones")
    return held


def aliases() -> Mapping[str, str]:
    """Each model type lineage.json names, its wrapper's and its language model's, by the registered
    family type it is read through."""
    held: dict[str, str] = {}
    for entry in entries():
        held[entry.model_type] = entry.candidate
        if entry.text_model_type is not None and entry.candidate_text is not None:
            held[entry.text_model_type] = entry.candidate_text
    return held


def structure(config: Mapping[str, object]) -> str:
    """The digest of what a release's config says it computes, its sizes aside: every field's name, every
    string and flag, each list of strings as the set of its values (a layer schedule's kinds, not its
    depth), and every number by its type alone, nested sections alike; storage and provenance fields
    (`_STORAGE`) out. A load admits a config by `exact`."""

    def shape(field: Json) -> Json:
        if isinstance(field, Mapping):
            return {key: shape(member) for key, member in sorted(field.items()) if key not in _STORAGE}
        if isinstance(field, bool) or field is None or isinstance(field, str):
            return field
        if isinstance(field, int | float):
            return type(field).__name__
        named = [member for member in field if isinstance(member, str)]
        if len(named) == len(field):
            return [*sorted(set(named))]
        return [shape(member) for member in field[:1]]

    shaped = shape(json.loads(json.dumps(config)))
    return hashlib.sha256(json.dumps(shaped, sort_keys=True).encode()).hexdigest()


def exact(config: Mapping[str, object]) -> str:
    """The digest of a config's every value, nested sections alike, its storage and provenance fields
    (`_STORAGE`) out: a verified release's (`Lineage.configs`), and a load's, which is admitted where they
    are one."""

    def kept(field: Json) -> Json:
        if isinstance(field, Mapping):
            return {key: kept(member) for key, member in field.items() if key not in _STORAGE}
        return [kept(member) for member in field] if isinstance(field, list) else field

    stated = kept(json.loads(json.dumps(config)))
    return hashlib.sha256(json.dumps(stated, sort_keys=True).encode()).hexdigest()


def admitted(config: Mapping[str, object], repo: str | None = None) -> Lineage | None:
    """The verified lineage `config` (a release's, or a wrapper's text config) loads through, the config one
    a verified release states (`exact`); None for a config of a type the file does not name. One of a named
    type no entry verified is refused (`unverified`): its family reads it, but nothing showed its code
    computes the same at its settings."""
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or model_type not in aliases():
        return None
    digest = exact(config)
    for entry in entries():
        if (model_type in (entry.model_type, entry.text_model_type)
                and (digest in entry.configs or ANY in entry.configs)):
            if entry.warning is not None:
                _warned(entry.warning, repo or entry.model_type)
            return entry
    raise unverified(model_type, aliases()[model_type], repo)


def code_digest(modules: Mapping[str, Path]) -> str:
    """The digest of a release's own code: each module its config's `auto_map` names and they import
    (`dew.interop.sources.code_modules`), by its path in the release and its bytes."""
    held = hashlib.sha256()
    for name in sorted(modules):
        contents = modules[name].read_bytes()
        held.update(f"{name}\0{len(contents)}\0".encode())
        held.update(contents)
    return held.hexdigest()


def verified_code(config: Mapping[str, object], digest: Callable[[], str], repo: str | None = None) -> None:
    """Refuse a release of a verified lineage (`admitted`) running code of its own (its config's `auto_map`)
    other than the code its verification read: `digest` (`code_digest` of the modules the config names,
    read where the release keeps them) one its entry records (`Lineage.code`). A config naming no code of
    its own runs transformers' class at the entry's commit, which its config admits alone; a candidate under
    verification (`ANY`) is how the code is read."""
    held = admitted(config, repo)
    if held is None or ANY in held.configs or not isinstance(config.get("auto_map"), Mapping):
        return
    found = digest()
    if found not in held.code:
        raise ValueError(
            f"{repo or held.model_type}: its config is one a verified release of {held.model_type!r} states, "
            f"but its own code (auto_map, digest {found}) is not the code that verification read; verify it "
            f"on the fleet with `{COMMAND.format(repo=repo or '<repo>')}`, which records it in "
            "dew/lineage.json")


def unread(config: Mapping[str, object]) -> frozenset[str]:
    """The fields of `config` (a release's, or its text config's) its verified lineage admits unread."""
    held = admitted(config)
    return frozenset(held.unread) if held is not None else frozenset()


def read_as(config: Mapping[str, object]) -> Mapping[str, object]:
    """`config` as its verified lineage's family reads it: its model types, the wrapper's, its language
    model's and its other sections' (`Lineage.sections`), the candidate's, and the fields admitted unread
    left out; `config` itself for a release of a type the file does not name. The source keeps its config as
    published, which a save writes."""
    held = admitted(config)
    if held is None:
        return config

    def kept(section: Mapping[str, object], model_type: str | None) -> Mapping[str, object]:
        return {**{key: value for key, value in section.items() if key not in held.unread},
                **({"model_type": model_type} if model_type is not None else {})}

    text = config.get("text_config")
    if config.get("model_type") == held.text_model_type:
        return kept(config, held.candidate_text)
    return {**kept(config, held.candidate),
            **({"text_config": kept(text, held.candidate_text)} if isinstance(text, Mapping) else {}),
            **{key: {**section, "model_type": model_type} for key, model_type in held.sections
               if isinstance(section := config.get(key), Mapping)}}


def unverified(model_type: str, candidate: str, repo: str | None) -> ValueError:
    """The refusal of a release whose lineage nothing verified: the family that may read it, and the
    command that verifies whether it computes the same."""
    return ValueError(
        f"model_type {model_type!r} is read by the registered family {candidate!r} as far as its fields and "
        f"weights show, but nothing verified that its modeling code computes what that family does (a "
        f"changed activation shows in neither); verify it on the fleet with `"
        f"{COMMAND.format(repo=repo or '<repo>')}`, which records it in dew/lineage.json")


@functools.cache
def _warned(warning: str, release: str) -> None:
    _log.warning("%s: %s", release, warning)
