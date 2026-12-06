#!/usr/bin/env python3
"""Verify releases of an unregistered model_type as a registered family's code under a new name, and
record them in src/dew/lineage.json (`dew._lineage`).

Run on the fleet, in the suite's environment with transformers at the commit holding the releases' classes
over it, as tools/inkling2_fixture.py runs, and beside it the Hub client that commit requires (one holding
Qwen 4's and Inkling 2's classes imports none below huggingface-hub 2.4) and tiktoken, which a release's
tokenizer stored as tiktoken's file (Qwen 4's) is read by:

    uv pip install --target .lineage --no-deps \
        'transformers @ git+https://github.com/huggingface/transformers@<commit>' 'huggingface-hub>=2.4,<3' \
        tiktoken
    PYTHONPATH=.lineage:src:tools .venv-3.12/bin/python tools/lineage_reference.py \
        <repo> [<repo> ...] --transformers <commit> [--write]

For each release, no weight downloaded: its config and its weight index's names and header shapes.

1. Candidates: each registered wrapper or decoder family whose reader takes the release's config under
   the family's own types (`structural_candidates`), the fields it leaves unread beside it.
2. Unread fields: admitted only where the release's own modeling code at that commit reads none of them
   (`read_by`); a candidate leaving one it reads is no candidate.
3. In a second process whose lineage file holds the candidate (`dew._lineage.FILE`): the release loads
   without its weights (every index name mapped through the candidate's tables, at its header shape), and
   tier 2's shrunken probe (`dew.interop.verify`) runs the release's own text causal LM from that commit
   against Dew's decoder through the candidate's text family, its logits and every gradient in float64.
   A wrapper's tower and projector are the candidate's where the release's modeling module defines them in
   the same source as the candidate's does, class names aside (`towers_alike`); else it is refused.

Every read of a release is at one Hub commit (`pinned`), resolved once. A release that passes every step is
written with `--write`, a record of its own: its configs' exact digests (`_lineage.exact`, the configs a
load admits), its structure digest, its commit, the transformers commit, the fields admitted unread and the
digest of its evidence; its load then reads it through the candidate as tier 2.
A release whose pass count the reference fixes where its config states a variable one (`VARIABLE`) is
recorded with the warning its load logs.
"""

import argparse
import ast
import hashlib
import importlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

COHORTS = "transformers"
"""The release the tool's types are checked against (tools/reference_releases.py); it runs over the
transformers commit holding the releases' classes, installed over it as the module's docstring says."""

ROOT = Path(__file__).resolve().parents[1]
LINEAGE = ROOT / "src" / "dew" / "lineage.json"

VARIABLE = {"is_varloop": "its config states a variable pass count (is_varloop), which its reference "
                          "implementation does not compute: its loop runs the fixed passes the reference "
                          "runs"}
"""Fields a release states for a behaviour its reference does not compute, each with the warning its load
logs once (`dew._lineage.Lineage.warning`)."""


def pinned(repo: str) -> str:
    """The Hub commit `repo`'s default branch is at now, which every read of one verification takes (its
    discovery, its probe and its record), so a branch moved meanwhile verifies nothing it does not record."""
    from huggingface_hub import HfApi

    commit = HfApi().model_info(repo).sha
    if commit is None:
        raise SystemExit(f"{repo}: the Hub names no commit for its default branch")
    return commit


def _release(repo: str, revision: str) -> tuple[dict, list[str]]:
    """A release's config and its weight index's names at `revision`, no weight downloaded
    (`sources.snapshot`)."""
    from dew.interop import sources

    directory = sources.snapshot(repo, revision, weights=False)
    config = json.loads((directory / "config.json").read_text())
    index = directory / "model.safetensors.index.json"
    names = sorted(json.loads(index.read_text())["weight_map"]) if index.is_file() else []
    return config, names


def released_code(repo: str, revision: str, config: dict) -> list[str]:
    """The digest of the code `repo`'s config names at `revision` (`auto_map`, `_lineage.code_digest`), which
    a load of it matches (`_lineage.verified_code`); none where it names none and transformers' own class
    runs it."""
    from dew import _lineage
    from dew.interop.decoder_parts import SourceCode
    from dew.interop.sources import code_modules

    auto_map = config.get("auto_map")
    if not isinstance(auto_map, dict):
        return []
    return [_lineage.code_digest(code_modules(SourceCode(repo, revision, auto_map)))]


def _stem(model_type: str) -> str:
    return model_type.removesuffix("_text")


def modeling_source(model_type: str) -> str:
    """The release's modeling module at the installed transformers, its text."""
    stem = _stem(model_type)
    return inspect.getsource(importlib.import_module(f"transformers.models.{stem}.modeling_{stem}"))


def read_by(source: str, fields: set[str]) -> set[str]:
    """The fields `source` reads: by attribute (`config.<field>`, any object's) or by its name quoted (a
    `getattr`'s, a dict's)."""
    return {field for field in fields if re.search(rf"\.{re.escape(field)}\b|[\"']{re.escape(field)}[\"']",
                                                   source)}


def _defined(source: str, prefix: str) -> dict[str, str]:
    """Each class `source` defines at its top level, by its name without `prefix`, its text with `prefix`
    taken out: its decorators and its body, as Python parses the class (`ast.ClassDef`)."""
    lines = source.splitlines()
    held = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name.startswith(prefix):
            start = min((decorator.lineno for decorator in node.decorator_list), default=node.lineno)
            text = "\n".join(lines[start - 1:node.end_lineno])
            held[node.name.removeprefix(prefix)] = re.sub(rf"\b{prefix}(?=\w)", "", text).strip()
    return held


def _prefix(source: str) -> str:
    match = re.search(r"(?m)^class (\w+?)PreTrainedModel\b", source)
    return match.group(1) if match else ""


def towers_alike(release_type: str, candidate_type: str) -> list[str]:
    """The tower and projector classes (`Vision`, `Visual`, `Patch`, `Merger` in their names) the release's
    modeling module defines otherwise than the candidate's does, class names aside: none where its towers
    are the candidate's code."""
    release, candidate = modeling_source(release_type), modeling_source(candidate_type)
    ours, theirs = _defined(release, _prefix(release)), _defined(candidate, _prefix(candidate))
    towers = [name for name in ours if re.search(r"Vision|Visual|Patch|Merger", name)]
    return [name for name in towers if theirs.get(name) != ours[name]]


def text_type(config: dict) -> str | None:
    """A wrapper release's text model type: its text config's, or, where it states none
    (Inkling-2-Small's), its config class's text sub-config's at the installed transformers."""
    from transformers import AutoConfig

    text = config.get("text_config")
    if not isinstance(text, dict):
        return None
    if text.get("model_type"):
        return text["model_type"]
    sub_configs = getattr(type(AutoConfig.for_model(config["model_type"])), "sub_configs", {})
    held = sub_configs.get("text_config")
    return getattr(held, "model_type", None)


def candidates(repo: str, config: dict) -> list[dict]:
    """The release's candidates (step 1) whose unread fields its own code reads none of (step 2)."""
    from dew.interop.hf_decoders import section_types, structural_candidates

    model_type, text_kind = config["model_type"], text_type(config)
    source = modeling_source(text_kind or model_type)
    found = []
    for kind, candidate_text, unread in structural_candidates(config):
        if read_by(source, set(unread)):
            print(f"{repo}: {kind} leaves {sorted(read_by(source, set(unread)))} unread, which "
                  f"{_stem(text_kind or model_type)}'s code reads", file=sys.stderr)
            continue
        found.append({"model_type": model_type, "text_model_type": text_kind, "candidate": kind,
                      "candidate_text": candidate_text, "unread": sorted(unread),
                      "warning": next((VARIABLE[field] for field in unread if field in VARIABLE), None),
                      "sections": section_types(config, kind)})
    return found


def verify(repo: str, entry: dict) -> dict:
    """Step 3, in a process whose lineage file holds `entry`: the release at `entry`'s revision, its load
    without weights and tier 2's probe of its text causal LM against the candidate's text family; its
    evidence."""
    from dew.interop import Pretrained, verify
    from dew.interop.hf_decoders import families

    config, names = _release(repo, entry["revision"])
    loaded = Pretrained.load(repo, revision=entry["revision"], weights=False)
    release_text, family_type = (entry["text_model_type"] or entry["model_type"],
                                 entry["candidate_text"] or entry["candidate"])
    text = {**(config.get("text_config") or config), "model_type": release_text}
    verdict = verify._verified(text, verify.ModelSource(release_text),
                               conventions=((family_type, families()[family_type]),))
    if not isinstance(verdict, verify.VerifiedMapping):
        raise SystemExit(f"{repo}: tier 2's probe refuses {family_type}: {verdict.reasons}")
    differing = towers_alike(entry["model_type"], entry["candidate"]) if entry["text_model_type"] else []
    if differing:
        raise SystemExit(f"{repo}: its towers {differing} are not {entry['candidate']}'s code")
    evidence = {"family": verdict.family, "reference": verdict.reference, "draws": verdict.draws,
                "inert": list(verdict.inert), "model": type(loaded.model).__name__, "names": len(names),
                "towers": "candidate's" if entry["text_model_type"] else None, "revision": entry["revision"]}
    return {**evidence, "digest": hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repos", nargs="+")
    parser.add_argument("--transformers", required=True, help="the commit the installed transformers is at")
    parser.add_argument("--write", action="store_true", help="record each verified release in lineage.json")
    parser.add_argument("--verify", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.verify is not None:
        print(json.dumps(verify(arguments.repos[0], json.loads(arguments.verify))))
        return
    from dew import _lineage

    held = json.loads(LINEAGE.read_text())["releases"] if LINEAGE.is_file() else []
    for repo in arguments.repos:
        revision = pinned(repo)
        config, _ = _release(repo, revision)
        text = config.get("text_config")
        found = candidates(repo, config)
        for entry in found:
            # The release at one commit, its configs, which a load admits exactly (`_lineage.exact`).
            entry = {**entry, "transformers": arguments.transformers, "structure": _lineage.structure(config),
                     "text_structure": _lineage.structure(text) if isinstance(text, dict) else None,
                     "configs": sorted({_lineage.exact(config),
                                        *([_lineage.exact(text)] if isinstance(text, dict) else [])}),
                     "repos": [repo], "revision": revision, "code": released_code(repo, revision, config)}
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as provisional:
                # Every config of its types while it is verified: the probe's shrunken ones among them.
                json.dump({"releases": [{**entry, "configs": [_lineage.ANY]}]}, provisional)
            run = subprocess.run([sys.executable, __file__, repo, "--transformers", arguments.transformers,
                                  "--verify", json.dumps(entry)],
                                 env={**os.environ, _lineage.FILE: provisional.name}, capture_output=True,
                                 text=True, check=False)
            if run.returncode:
                # Its traceback's last lines, each cut short: a refusal naming hundreds of tensors keeps its
                # head; a process killed (a signal, its return code negative) states nothing more.
                shown = "\n".join(line[:600] for line in run.stderr.splitlines()[-12:])
                print(f"{repo}: {entry['candidate']} refused (exit {run.returncode}):\n{shown}",
                      file=sys.stderr)
                continue
            evidence = json.loads(run.stdout.strip().splitlines()[-1])
            verified = {**entry, "evidence": evidence["digest"]}
            print(json.dumps({"repo": repo, "verified": verified, "evidence": evidence}))
            # One record a verified release, its reading and evidence its own; a release verified again
            # replaces its record.
            held = [*(each for each in held if each["repos"] != [repo]), verified]
            break
        else:
            print(f"{repo}: " + ("no candidate verified" if found else
                                 "no registered family reads its config (`structural_candidates`)"),
                  file=sys.stderr)
    if arguments.write:
        LINEAGE.write_text(json.dumps({"releases": held}, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
