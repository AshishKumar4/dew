"""A template's trace-time derivations (`derive._derived`'s forms at one tile) stored across processes in
Dew's cache, so a process traces a fixed tile's forms from what an earlier one derived, and read from a
store no run writes (`shipped`: a built package's, the derivations its declared steps' templates request,
derived as it was built by `tools/derived_catalogue.py`, or one a site built), after Dew's cache's
(docs/design/algebra.md §6.5).

A derivation is a pure function of what it reads: its declaration's traced program (its structural digest,
`terms.jaxpr_digest`, and its captured constants' values), its walked axes, its tile's shapes and dtypes,
its numerics' class and limits, the context its forms are priced and traced in (`setting.context`), the rule
sets it saturates with (by name, each as the source registers it, immutable, `rules.sourced`; a set
registered at run time stores nothing), the code a derivation runs (`DERIVING`) and egglog's and JAX's
versions, each its exact build's (Dew's patched egglog build where pyproject.toml pins one, upstream's
release elsewhere): an entry is read only by the egglog that derived it, so a shipped one is read where the
package's build was derived and derived afresh elsewhere, never an entry another build could saturate or
extract otherwise. The program's digest states each primitive by its name, so a program is keyed only where
each of its primitives, at every depth, is the one JAX binds to its name (`named_primitives`): a region tells
primitives apart by identity (`terms.OPERATIONS`), and a user's primitive of a JAX name is not keyed.
An entry is keyed by all of them (`key`, each part by the algebra's structural key, `terms.plain_key`: an
unordered collection sorted, a structure by its fields, a part held by identity keying nothing), every mesh by
its axes' names and types and none of their sizes (`terms.unsized`), beside its region in order (`_inventory`:
each output, opaque input and shaped term, its parameter slots normalized): a derivation reads whether an axis
is explicit or manual (`terms.unplaced_equation`, a tangent sum's add), never its size, so a run on one device
and one on eight read one entry (its forms in a process, which hold their mesh's avals, are kept per mesh,
`setting.context`). Written whole (`dew._files.write_atomically`) and read back exactly: each chosen term
through the Term language's constructors (`CONSTRUCTORS`, `get_callable_args`), its arguments as their
literals, a vector as written (egglog writes it typed or not, each a term of its own), each term once in a
table its forms index (`_Writer`: a term its forms share is written once); the parameters, literals and shapes
the derivation appended to its region past its trace by their primitive's name and their values' types, in
their order (the shapes it appended, its appended literals' own, `_appended`), the region itself traced
afresh. No value is pickled or evaluated. An entry's text is digested with its name (`_summed`), and one whose
digest is not its own is not decoded; an entry is checked against the region it extends as it decodes (each
value of its kind, each term's leaf, literal, parameter and state in range, each state of a side its form
reads, each count and part of its forms the region's) before any of it is taken, and the region extended once
all of it has read.

A derivation a key cannot state (a value held by identity, an outer trace's or a device's) or a value the
codec cannot state is derived afresh and not stored, as is one whose entry cannot be written; an entry whose
text is not its own (`Torn`: a write a crash cut short) is derived afresh past and written whole, and one of
its own text that fails to decode raises (`loaded`). Under the extractor's oracle (`Passes.checked`) an
entry is one a derivation the oracle held wrote, its key holding the oracle's own inputs
(`dew.algebra.extract.oracle`). Each outcome is recorded (`records.record_stored`), which the kernel report
reads."""

from __future__ import annotations

import ast
import dataclasses
import enum
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import re
import sys
import textwrap
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np
from jax.core import ShapedArray
from jax.extend.core import Jaxpr, Primitive, primitives

import _rime
from dew import _code, _environment, _files
from dew._builds import dew_cache_dir
from dew.algebra import records, rules, terms
from dew.algebra.terms import Term

if TYPE_CHECKING:
    from dew.algebra.derive import _Forms

_log = logging.getLogger(__name__)

FORMAT = 8
"""The entries' layout and key, in every key: an entry of another is never read (`RIMEDER1` framed)."""

CONSTRUCTORS: Mapping[str, Callable] = {
    **{written.constructor: getattr(Term, written.constructor) for written in terms.WRITTEN.values()},
    **{name: getattr(Term, name) for name in ("leaf", "literal", "state")}}
"""The constructors a derived form is written in, by name: each operation of the language (`terms.WRITTEN`)
and the terms an evaluation reads beside them, a tile's leaf, a literal and a carried state."""

_NAMED = {terms.ref(constructor): name for name, constructor in CONSTRUCTORS.items()}
"""Each of `CONSTRUCTORS`' names by its reference (`terms.made_by`)."""

class Unstated(Exception):
    """A value the store's key or codec does not state: its derivation is not stored."""


class Torn(ValueError):
    """An entry whose text is not the one written under its name (`_summed`): a write a crash cut short, its
    rename reaching the disk before its body (`written` renames unflushed), or a file damaged since. No writer
    wrote it, so it is read as no entry (`loaded`), where one whose own text fails to decode raises."""


SHIPPED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "derived")
"""The entries a built package ships (`tools/derived_catalogue.py`, its package data): none in a checkout
of the source, whose tree holds none (`.gitignore`)."""


def directory() -> str:
    """Where the entries a process writes are, read before the read-only ones (`shipped`): `DEW_DERIVED_DIR`
    where it is set (a store many processes and machines share, each entry written whole by its one rename,
    `written`: two writers of one name write one record, its key every input of its derivation), else beside
    the compilation cache as every sidecar is (`_cache.kept_beside`, `dew-derived`), so one configured
    location keeps a node's programs and its derivations alike; Dew's own cache's where that cache is a
    bucket's, which keeps no sidecar."""
    from dew._cache import kept_beside

    kept = kept_beside("dew-derived", variable="DEW_DERIVED_DIR")
    return str(kept) if kept is not None else os.path.join(dew_cache_dir(), "algebra", "derived")


def shipped() -> str:
    """Where the read-only entries are, read after Dew's cache's and never written: `DEW_DERIVATIONS` where
    it is set (a store `tools/derived_catalogue.py` built for a site's own GPUs and meshes, every run of it
    reading it), else the package's (`SHIPPED`)."""
    return _environment.read("DEW_DERIVATIONS") or SHIPPED


DERIVING = ("dew.algebra", "dew.nn.programs", "dew.nn.precision_values", "dew.nn.division_primitive",
            "dew.nn.kernels.targets", "dew._rime.facts", "dew._rime.op_work",
            "dew._rime.algebra", "dew._rime.algebra_proofs")
"""The packages and modules whose code in `derive`'s closure a derivation runs, keyed (`key`): the algebra's
(its rules, engine, extractor, codec and pricing), the dtype and precision tables its proofs and prices
read, and the templates' pricing, product modes, device facts and the program forms it prices. What else
the closure imports a derivation reads as values (its context, `setting.context`: a target's pricing facts,
the run's numerics; its traced program, by its digest), so no other module's edit moves an entry."""


def key(closed, indexed: tuple[list, Mapping[Hashable, int]] | None, sets: Sequence[str],
        parts: Sequence[object]) -> str | None:
    """The entry's name of a derivation of the traced `closed` saturated with the source's rule sets named
    `sets` (`rules.sourced`), in their order, beside `parts` (everything else it reads, `derive._derived`'s),
    each by the algebra's structural key (`terms.plain_key`), every mesh among them by its axes' names and
    types (`terms.unsized`), and egglog's, JAX's, NumPy's and Python's versions and the code a derivation
    runs (`derive`'s closure within `DERIVING`, `dew._code.code_digest`), so a store shared across
    machines reads an entry only where every input of its derivation is the reader's, and an edit of other
    code (a model's, a training loop's, a product's traced again) keeps it; None where a primitive cannot be
    identified by name, a captured constant lives on a device or in an outer trace, or any part is held by
    identity."""
    if not named_primitives(closed):
        _log.info("a derivation not keyed: a primitive its name does not identify")
        return None
    if not all(isinstance(const, (np.ndarray, np.generic, bool, int, float)) for const in closed.consts):
        _log.info("a derivation not keyed: a constant on a device")
        return None
    with terms.unsized():
        digest, opaques = terms.jaxpr_digest(closed, in_process=False)
        code = _code.code_digest("dew.algebra.derive", within=DERIVING)
        if indexed is None:
            stated = None
        else:
            table, outputs, opaque, shaped, params = indexed[0]
            stated = terms.plain_key((list(closed.consts), written_digest(table, outputs, opaque), shaped,
                                      params, list(sets), tuple(parts), *versions(), code))
    if opaques or stated is None:
        _log.info("a derivation not keyed: a program or part held by identity")
        return None
    return hashlib.blake2b(repr((FORMAT, digest, stated)).encode(), digest_size=20).hexdigest()


def written_digest(*written: list) -> str:
    """The digest of a region's terms as the store writes them (`inventory`'s table, its outputs' and opaque
    inputs' indices: lists of names, integers and hex texts), which a key holds in their place (`key`,
    `dew.algebra.derive._shape_of`): their structural key walked every element at every lookup, a stored
    hit's most."""
    return hashlib.blake2b(json.dumps(written, separators=(",", ":")).encode(), digest_size=20).hexdigest()


@functools.cache
def versions() -> tuple[str, str, str, tuple[int, ...]]:
    """Rime's version + Rust algebra source digest, JAX's, NumPy's and Python's versions (`key`)."""
    return (
        f"{_rime.RIME_CORE_VERSION}+{_rime.RIME_ALGEBRA_SOURCE_DIGEST[:16]}",
        jax.__version__,
        np.__version__,
        tuple(sys.version_info[:2]),
    )


def loaded(name: str, region: terms.Region, assembled: Callable[..., _Forms], *,
           rescaled: frozenset[str]) -> tuple[_Forms, dict] | None:
    """The stored derivation `name` over `region`, and its record (which a class of sizes binds at its
    others, `dew.algebra.derive._classed`), traced afresh, its appended parameters, literals and
    shapes replayed once the whole entry reads (`assembled(record, decoded=..., ...)` its forms, each decoded
    term checked against the region, `_Decoded`, a rescale reading an exponential of `rescaled`, those its
    declaration's own rescale reads, `_operated`); None where none is stored or the entry is not its own
    (`Torn`: a write a crash cut short, which no writer wrote). Read from Dew's cache where it holds the
    entry, else from the read-only ones (`shipped`). An entry that fails to open, or of its own text fails to
    decode, raises, its path named: entries are keyed by the code, egglog and JAX that read them (`key`), so
    such an entry is no state a run leaves, and none is ever read in its region's place."""
    try:
        found = _rime.algebra_store_read_from_dirs(
            [directory(), shipped()], f"{name}.json", _store_key(name)
        )
    except _rime.StoreTornError:
        _log.info("the stored derivation %s is torn: derived afresh and written whole", name)
        return None
    if found is None:
        _log.debug("no stored derivation %s: derived afresh", name)
        return None
    path, payload = found
    try:
        record = _decode_payload(payload)
        made = bound(record, region, assembled, rescaled=rescaled)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, RecursionError) as failed:
        raise ValueError(f"the stored derivation {path} fails to read: {failed}") from failed
    records.record_stored("hit")
    return made, record


def bound(record: Mapping, region: terms.Region, assembled: Callable[..., _Forms], *,
          rescaled: frozenset[str], resized: Callable[[Mapping], dict] | None = None) -> _Forms:
    """The forms `record` holds (`record_of`'s) over `region`, traced afresh, its appended parameters,
    literals and shapes replayed once the whole record reads (`assembled(record, decoded=..., ...)` its
    forms, each decoded term checked against the region, `_Decoded`, a rescale reading an exponential of
    `rescaled`, `_operated`; each appended parameter's values `resized` where given, a record of another
    size of the region's class, `dew.algebra.derive._classed`): the region extended past what it traced once
    every form decodes, and left as traced where one fails (`KeyError`, `TypeError`, `ValueError`,
    `IndexError`, `OverflowError`, `RecursionError` or egglog's `ConvertError`)."""
    if (record.get("params_from"), record.get("literals_from"), record.get("shapes_from")) != (
            len(region.params), len(region.literals), len(region.shapes)):
        raise ValueError("an entry of another trace's region")
    params = [parameter(entry) for entry in _listed(record["params"])]
    if resized is not None:
        params = [(primitive, resized(values)) for primitive, values in params]
    literals = [_literal(value) for value in _listed(record["literals"])]
    decoded = _decoded(_listed(record["terms"]), leaves=region.leaves,
                       literals=len(region.literals) + len(literals),
                       primitives=[primitive for primitive, _ in (*region.params, *params)],
                       states=len(_listed(record["steps"])), rescaled=rescaled)
    made = assembled(record, decoded=decoded, value=_value)
    # Each literal a derivation appends is shaped as it is (`_appended`).
    shapes = [(Term.literal(index), literal.shape)
              for index, literal in enumerate(literals, start=len(region.literals))]
    region.params.extend(params)
    region.literals.extend(literals)
    for term, extent in shapes:
        region.shaped(term, extent)
    return made


def inventory(region: terms.Region) -> tuple[list, Mapping[Hashable, int]] | None:
    """One table of the traced region's terms, outputs, opaque inputs, shapes and indexed parameters.
    Both the size class and the persistent key use this order. Return each term's index beside it."""
    writer = _Writer()
    try:
        outputs = [writer.maybe(term) for term in region.outputs]
        opaque = [[writer.maybe(term) for term in held.inputs] for held in region.opaque]
        shaped = [[writer.term(term), list(extent)] for term, extent in region.shapes]
    except Unstated as unstated:
        _log.info("a derivation not keyed: its region holds %s", unstated)
        return None
    return [writer.table, outputs, opaque, shaped,
            [(primitive.name, params) for primitive, params in region.params]], writer.at


def _one_directory(first: str, second: str) -> bool:
    """Whether `first` and `second` are one directory: one path once resolved (whatever either holds now, a
    directory replaced between two reads among them), or one file where both exist (`os.path.samefile`: two
    mounts of one). An error reading either but its absence is raised (`stored` counts it unstorable)."""
    if os.path.realpath(first) == os.path.realpath(second):
        return True
    try:
        return os.path.samefile(first, second)
    except FileNotFoundError:
        return False


def entry(path: str | os.PathLike) -> bool:
    """Whether the file at `path` is a store's entry: named by a key, its text its own and this format's
    (`_record`), as `loaded` reads one."""
    name = os.path.basename(path).removesuffix(".json")
    if not re.fullmatch(r"[0-9a-f]{40}", name) or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as file:
            _record(name, file.read())
    except (OSError, ValueError, RecursionError):
        return False
    return True


def _store_key(name: str) -> str:
    """Domain-separated 32-byte BLAKE3 key hex binding `RIMEDER1` frames to `name`."""
    return _rime.blake3_domain_bytes("dew.algebra.stored.v1", name.encode("utf-8"))


def _decode_payload(payload: bytes, layout: int = FORMAT) -> dict:
    record = json.loads(payload.decode("utf-8"))
    if not isinstance(record, dict) or record.get("format") != layout:
        raise ValueError("an entry of another layout")
    return record


def _record(name: str, text: bytes, layout: int = FORMAT) -> dict:
    """The record an entry `name` of `text` holds, BLAKE3-verified by `rime-algebra` (`RIMEDER1`)
    before JSON decoding (`Torn` on checksum/magic/key failure) and checked against `layout`."""
    try:
        payload = _rime.algebra_store_decode(_store_key(name), text)
    except _rime.StoreTornError as err:
        raise Torn(str(err)) from None
    return _decode_payload(payload, layout)


def _framed(name: str, record: Mapping) -> bytes:
    """`record` encoded as a self-verifying `RIMEDER1` BLAKE3 binary frame bound to `name`."""
    body = json.dumps(record, sort_keys=True).encode("utf-8")
    return _rime.algebra_store_encode(_store_key(name), body)


def _write_framed(path: str, name: str, record: Mapping) -> None:
    if _one_directory(directory(), shipped()):
        raise Unstated("Dew's cache is the read-only store (`DEW_DERIVATIONS`), never written")
    body = json.dumps(record, sort_keys=True).encode("utf-8")
    _rime.algebra_store_write_file(path, _store_key(name), body)


def stored(name: str, region: terms.Region, params_from: int, literals_from: int, shapes_from: int,
           encoded: Callable[..., Mapping[str, object]]) -> dict | None:
    """Write a derivation's forms derived afresh over `region` as the entry `name` (`record_of`'s record),
    and the record, which a class of sizes binds at its others (`dew.algebra.derive._classed`): counted
    `miss` once written; `unstorable`, and not written, where the codec does not state it (no record) or the
    entry cannot be written."""
    record = None
    try:
        record = record_of(region, params_from, literals_from, shapes_from, encoded)
        written(name, record)
    except (Unstated, OSError) as unstated:
        _log.info("a derivation not stored: %s", unstated)
        records.record_stored("unstorable")
        return record
    records.record_stored("miss")
    return record


def record_of(region: terms.Region, params_from: int, literals_from: int, shapes_from: int,
              encoded: Callable[..., Mapping[str, object]]) -> dict:
    """A derivation's forms over `region` as a record (`encoded(term=..., maybe=..., value=...)` its forms,
    each term by its index in one table of the codec's), with the parameters, literals and shapes the
    derivation appended to its region past `params_from`, `literals_from` and `shapes_from`: what an entry
    holds (`stored`) and a family of its structure (`dew.algebra.derive._Family`); `Unstated` where the
    codec does not state it."""
    writer = _Writer()
    forms = encoded(term=writer.term, maybe=writer.maybe, value=encoded_value)
    _appended(region, literals_from, shapes_from)
    return {"format": FORMAT, "params_from": params_from, "literals_from": literals_from,
            "shapes_from": shapes_from,
            # Each parameter in its order: a primitive's parameters bind as traced.
            "params": [encoded_parameter(primitive, params)
                       for primitive, params in region.params[params_from:]],
            "literals": [encoded_value(np.asarray(value)) for value in region.literals[literals_from:]],
            **forms, "terms": writer.table}


def encoded_parameter(primitive: Primitive, params: Mapping) -> list:
    """A parameter as a record holds it (`record_of`; `_parameter` reads it back)."""
    return [_primitive_name(primitive), [[key, encoded_value(value)] for key, value in params.items()]]


def written(name: str, record: Mapping) -> None:
    """`record` written as the entry `name` in Dew's cache via Rust `rime-algebra`'s atomic `RIMEDER1`
    file store (`Unstated` where Dew's cache is the read-only store, `OSError` on write failure)."""
    _write_framed(os.path.join(directory(), f"{name}.json"), name, record)


def _write(path: str, text: str | bytes) -> None:
    if _one_directory(directory(), shipped()):
        raise Unstated("Dew's cache is the read-only store (`DEW_DERIVATIONS`), never written")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _files.write_atomically(path, text, durable=False)


AS_WRITTEN = "as-written"
"""The directory, within the store's (`directory`), of the bodies the program pass leaves as written
(`dew.algebra.program._closed`): each an empty entry named by the body, what its rewrite read and the code
that rewrote it (`dew.algebra.program._as_written_name`), so a process starting cold walks none of them
again."""


def as_written(name: str) -> bool:
    """Whether a process kept `name`'s body as one the pass leaves as written (`keep_as_written`), in Dew's
    cache or the read-only store: a `hit` where it did."""
    found = any(os.path.exists(os.path.join(held, AS_WRITTEN, name)) for held in (directory(), shipped()))
    if found:
        records.record_stored("hit")
    return found


def keep_as_written(name: str) -> None:
    """`name`'s body kept as one the pass leaves as written (`as_written`): an empty entry, renamed into place
    whole, a `miss`; `unstorable` where the store is the read-only one or cannot be written, the body walked
    again where next asked."""
    try:
        _write(os.path.join(directory(), AS_WRITTEN, name), "")
    except (OSError, Unstated) as error:
        _log.info("the body %s left as written not kept: %s", name, error)
        records.record_stored("unstorable")
        return
    records.record_stored("miss")


VERDICTS = "verdicts"
"""The oracle's verdicts' directory within the store's (`directory`): each an integer program's solution
(`dew.algebra.extract._Program._least`), named by the program, its solver's identity and the code that
writes and reads it (`verdict_code`)."""

VERDICT_FORMAT = _rime.ALGEBRA_VERDICT_FORMAT
"""The layout of a verdict's record (`keep_verdict`): its optimum, variables' values, and optional dual
bound."""


class Verdict(NamedTuple):
    """The oracle's verdict as one read of the store found it (`verdict`): `held` its optimum and its
    variables' values, None where it was `missing` (no file) or `refused` (a file whose text is not its own,
    `_record`, or a record of another layout, width or no finite optimum), plus optional `dual_bound`."""

    held: tuple[float, np.ndarray] | None
    refused: bool
    dual_bound: float | None = None


def verdict(name: str, width: int) -> Verdict:
    """The oracle's verdict `name` as `keep_verdict` wrote it, its optimum and its `width` variables' values,
    and whether a file its read found was refused: all of one read, so a verdict another process keeps after
    it found none never reads as refused (row 15830)."""
    try:
        payload = _rime.algebra_store_read_file(_verdict_path(name), _store_key(name))
    except _rime.StoreTornError as error:
        _log.debug("the oracle's verdict %s is torn: %s", name, error)
        return Verdict(None, refused=True)
    except OSError as error:
        _log.debug("the oracle's verdict %s not read: %s", name, error)
        return Verdict(None, refused=True)
    if payload is None:
        return Verdict(None, refused=False)
    try:
        record = _decode_payload(payload, VERDICT_FORMAT)
        raw_opt = record["optimum"]
        raw_chosen = record["chosen"]
        raw_db = record.get("dual_bound")
        bad_opt = isinstance(raw_opt, bool) or not isinstance(raw_opt, (int, float))
        bad_chosen = not isinstance(raw_chosen, list) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_chosen
        )
        bad_db = raw_db is not None and (
            isinstance(raw_db, bool) or not isinstance(raw_db, (int, float))
        )
        if bad_opt or bad_chosen or bad_db:
            raise TypeError("non-numeric verdict field")
        optimum, chosen = float(raw_opt), np.asarray(raw_chosen, float)
        dual_bound = None if raw_db is None else float(raw_db)
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError) as error:
        _log.debug("the oracle's verdict %s not read: %s", name, error)
        return Verdict(None, refused=True)
    if (chosen.shape != (width,) or not math.isfinite(optimum) or not np.isfinite(chosen).all()
            or (dual_bound is not None and not math.isfinite(dual_bound))):
        _log.debug("the oracle's verdict %s is of another program's width or holds no finite optimum", name)
        return Verdict(None, refused=True)
    return Verdict((optimum, chosen), refused=False, dual_bound=dual_bound)


def keep_verdict(
    name: str, optimum: float, chosen: np.ndarray, *, dual_bound: float | None = None
) -> None:
    """The oracle's verdict `name`, `optimum` at `chosen` (with optional verified `dual_bound`), written
    where the store is written, as `written` writes an entry (not flushed: a torn one is no verdict,
    `verdict`); none where it is the read-only store or cannot be written, the program solved again where
    next asked."""
    try:
        record: dict[str, object] = {
            "format": VERDICT_FORMAT,
            "optimum": float(optimum),
            "chosen": np.asarray(chosen, float).tolist(),
        }
        if dual_bound is not None:
            record["dual_bound"] = float(dual_bound)
        _write_framed(_verdict_path(name), name, record)
    except (OSError, Unstated) as error:
        _log.debug("the oracle's verdict %s not kept: %s", name, error)


def _verdict_path(name: str) -> str:
    return os.path.join(directory(), VERDICTS, f"{name}.json")


@functools.cache
def verdict_code(*writers: Callable) -> str | None:
    """The digest of the code that produces and encodes a verdict: `writers` (the solve and its result's
    handling, `dew.algebra.extract._solved`) and this module's verdict codec (`verdict`, `keep_verdict`,
    their path and frame, `_record`, `_framed`, `_summed`, and `VERDICT_FORMAT`), each function by its syntax
    without its docstring (`_syntax`), which every verdict's name holds (`dew.algebra.extract._verdict_name`):
    a verdict kept by another writer's code (a lane's tree sharing the store with main's) is none of a
    reader's, while any other code's change (a derivation's, the extractor's, the program's statement, which
    the program's own arrays name) reads the verdicts kept before it (row 15797). None where that code's
    source cannot be read (a sourceless import, a checkout whose file is gone since it was imported): no
    verdict is named, read or kept then, and every program is solved."""
    digest = hashlib.blake2b(
        f"{VERDICT_FORMAT}:{_rime.ALGEBRA_STORE_FORMAT_VERSION}:{_rime.RIME_ALGEBRA_SOURCE_DIGEST}".encode(),
        digest_size=20,
    )
    try:
        codec_fns = (
            *writers,
            verdict,
            keep_verdict,
            _verdict_path,
            _write_framed,
            _decode_payload,
            _store_key,
        )
        for function in codec_fns:
            digest.update(_syntax(function).encode())
    except (OSError, TypeError) as unread:
        _log.info("the oracle's verdicts are neither read nor kept: their code is unread: %s", unread)
        return None
    return digest.hexdigest()


def _syntax(function: Callable) -> str:
    """`function`'s definition as its syntax tree states it (`ast.dump`), its docstring dropped: what its code
    computes, a comment's or a docstring's edit none of it (`verdict_code`)."""
    (made,) = ast.parse(textwrap.dedent(inspect.getsource(function))).body
    if (isinstance(made, ast.FunctionDef | ast.AsyncFunctionDef) and isinstance(made.body[0], ast.Expr)
            and isinstance(made.body[0].value, ast.Constant) and isinstance(made.body[0].value.value, str)):
        made.body = made.body[1:]
    return ast.dump(made)


def _appended(region: terms.Region, literals_from: int, shapes_from: int) -> None:
    """That the shapes a derivation appended to `region` past `shapes_from` are its literals' appended past
    `literals_from`, each in its order at its own shape, as a reading replays them (`loaded`); `Unstated`
    otherwise."""
    held = [(terms.key(term), tuple(extent)) for term, extent in region.shapes[shapes_from:]]
    if held != [(terms.key(Term.literal(index)), np.shape(region.literals[index]))
                for index in range(literals_from, len(region.literals))]:
        raise Unstated("a derivation's appended shapes are not its appended literals'")


def _called(term) -> tuple[str, tuple]:
    """`term`'s constructor's name and its arguments (`CONSTRUCTORS`, by reference: `terms.made_by`)."""
    made = terms.made_by(term)
    if made is None or (name := _NAMED.get(made)) is None:
        raise Unstated(f"a term of no stored constructor: {str(term)[:80]}")
    return name, terms.arguments(term)


class _Writer:
    """An entry's terms as it writes them: each term once, in a table (`table`) of its constructor's name and
    its arguments, a term argument by its index there, every argument of an entry's before it; a form by its
    term's index (`term`). A term its forms share is written once, as egglog holds it once (`terms.key`)."""

    def __init__(self):
        self.table: list[list] = []
        self.at: dict[Hashable, int] = {}

    def term(self, term: Term) -> int:
        """`term`'s index in the table, it and each of its terms written where they are not yet."""
        pending: list[tuple[Term, tuple[str, tuple] | None]] = [(term, None)]
        while pending:
            held, called = pending.pop()
            if terms.key(held) in self.at:
                continue
            if called is None:
                called = _called(held)
                pending.append((held, called))
                pending.extend((argument, None) for argument in called[1] if isinstance(argument, Term))
                continue
            name, args = called
            self.table.append([name, [self._argument(argument) for argument in args]])
            self.at[terms.key(held)] = len(self.table) - 1
        return self.at[terms.key(term)]

    def maybe(self, term: Term | None) -> int | None:
        return None if term is None else self.term(term)

    def _argument(self, argument) -> list:
        if isinstance(argument, Term):
            return ["t", self.at[terms.key(argument)]]
        if integral(argument):
            return ["i", int(argument)]
        if isinstance(argument, str):
            return ["s", argument]
        if isinstance(argument, float):
            return ["f", float(argument).hex()]
        if isinstance(argument, tuple) and all(integral(axis) for axis in argument):
            return ["v", [["i", int(axis)] for axis in argument]]
        raise Unstated(f"an argument of no stored kind: {str(argument)[:80]}")


@dataclasses.dataclass(frozen=True)
class _Decoded:
    """An entry's table of terms decoded (`_decoded`), each with the sides of the states it reads (`reads`):
    a form by its index, read where every state it reads is of a side the form reads (`sides`: a step's and
    a finish's the walk's own, 0; a merge's either walk's, 0 or 1; a region's term none; `ValueError`
    otherwise)."""

    terms: tuple[Term, ...]
    reads: tuple[frozenset[int], ...]

    def __call__(self, index: int, *, sides: tuple[int, ...]) -> Term:
        if not (integral(index) and 0 <= index < len(self.terms)):
            raise ValueError(f"a form {index!r} past its entry's terms")
        if not self.reads[index] <= frozenset(sides):
            raise ValueError(f"a form reading states of sides {sorted(self.reads[index])}, not {sides}")
        return self.terms[index]

    def maybe(self, index: int | None, *, sides: tuple[int, ...]) -> Term | None:
        return None if index is None else self(index, sides=sides)


def _decoded(table: list, *, leaves: int, literals: int, primitives: Sequence[Primitive],
             states: int, rescaled: frozenset[str] = frozenset()) -> _Decoded:
    """An entry's `table` (`_Writer.table`) decoded over a region of `leaves` leaves, `literals` literals and
    parameters of `primitives` (its own appended ones counted), carrying `states` states, each term checked
    as it is built: each argument of its kind and a term's one before it, a leaf, a literal, an operation's
    parameters and a state in range, an operation's parameters its own (`_operated`; a rescale's an
    exponential of `rescaled`, none by default), a state of side 0 or 1, each name a constructor's
    (`ValueError` otherwise)."""
    made: list[Term] = []
    reads: list[frozenset[int]] = []
    for entry in table:
        name, arguments = _listed(entry)
        constructor = CONSTRUCTORS[name]
        read: frozenset[int] = frozenset()
        values = []
        for argument in _listed(arguments):
            kind, value = _listed(argument)
            if kind == "t":
                if not (integral(value) and 0 <= value < len(made)):
                    raise ValueError(f"a term argument {value!r} not before its term")
                read |= reads[value]
                values.append(made[value])
            else:
                values.append(_argument(kind, value))
        if name == "state":
            slot, side = (terms.integer(value) for value in values)
            if not (0 <= slot < states and side in (0, 1)):
                raise ValueError(f"a state {slot} of side {side} past its forms'")
            read = frozenset({side})
        elif name in ("leaf", "literal"):
            # A leaf's and a literal's index, its first argument.
            if not 0 <= terms.integer(values[0]) < (leaves if name == "leaf" else literals):
                raise ValueError(f"a {name} past its region's")
        elif values and integral(values[-1]):
            # An operation's parameters by index, its last argument where it is one.
            if not 0 <= (index := terms.integer(values[-1])) < len(primitives):
                raise ValueError(f"a {name}'s parameters past its region's")
            _operated(name, values, primitives[index], rescaled)
        made.append(constructor(*values))
        reads.append(read)
    return _Decoded(tuple(made), tuple(reads))


def _operated(name: str, values: list, primitive: Primitive, rescaled: frozenset[str]) -> None:
    """That the parameters of `primitive` a term of constructor `name` over `values` reads are an operation's
    the term writes (`terms.operations_written`), the primitive's own (`terms.OPERATIONS`, by identity):
    where it holds a name (its second argument), the operation of that symbol or monoid, a fused
    multiply-add's name the operation it binds as (`rules.BOUND_AS`). A derived walk's rescale
    (`terms.RESCALE`), no program's operation, reads an exponential's (`derive.scales`) of `rescaled`, those
    its declaration's own rescale reads: none where it states no rescale, whose walk writes none. `ValueError`
    otherwise."""
    named = terms.text(values[1]) if len(values) > 1 and isinstance(values[1], str) else None
    operation = terms.OPERATIONS.get(primitive)
    if name == "binary" and named == terms.RESCALE:
        if operation is None or operation.symbol not in rescaled:
            raise ValueError(f"a rescale reading {primitive}'s parameters, no exponential of "
                             f"{sorted(rescaled)}")
        return
    bound = None if named is None else rules.BOUND_AS.get(named, named)
    if operation is None or operation not in (terms.operations_written(name, bound) or ()):
        raise ValueError(f"a {name} {named or ''} reading {primitive}'s parameters")


def _argument(kind: str, value):
    """A term's argument other than a term, of its `kind`, checked of its type."""
    if kind == "i" and integral(value):
        return int(value)
    if kind == "s" and isinstance(value, str):
        return value
    if kind == "f" and isinstance(value, str):
        return float.fromhex(value)
    if kind in ("v", "u"):
        axes = [_listed(axis) for axis in _listed(value)]
        if not all(len(axis) == 2 and axis[0] == "i" and integral(axis[1]) for axis in axes) or (
                kind == "u" and not axes):
            raise ValueError(f"a vector {value!r} of no integers")
        return tuple(int(axis[1]) for axis in axes)
    raise ValueError(f"an argument of no stored kind {kind!r}")


def integral(value) -> bool:
    """Whether `value`, read from JSON, is an integer (a boolean is not): an index or count an entry
    states."""
    return isinstance(value, int) and not isinstance(value, bool)


def _listed(value) -> list:
    """`value`, read from JSON, where it is a list (`ValueError` otherwise)."""
    if isinstance(value, list):
        return value
    raise ValueError(f"a {type(value).__name__} where a list is written")


def _extent(value) -> tuple[int, ...]:
    """A shape read from JSON: a list of nonnegative integers."""
    if not all(integral(size) and size >= 0 for size in _listed(value)):
        raise ValueError(f"a shape {value!r} of no sizes")
    return tuple(value)


def _literal(encoded) -> np.ndarray:
    """An appended literal read from JSON: an array, as a derivation appends one (`np.asarray`)."""
    value = _value(encoded)
    if not isinstance(value, np.ndarray):
        raise ValueError(f"a literal of {type(value).__name__}, no array")
    return value


def parameter(entry) -> tuple[Primitive, dict]:
    """An appended parameter read from JSON: its primitive by name and its values by theirs."""
    primitive, given = _listed(entry)
    values = {}
    for pair in _listed(given):
        name, value = _listed(pair)
        if not isinstance(name, str):
            raise ValueError(f"a parameter named {name!r}")
        values[name] = _value(value)
    # A primitive read by its name (`_primitives`).
    return _primitives()[primitive], values


@functools.cache
def _primitives() -> Mapping[str, Primitive]:
    """JAX's primitives by their names, as `jax.lax` and `jax.extend.core.primitives` bind them, a name two
    of them share left out: what a program's digest and a stored parameter name."""
    held: dict[str, dict[int, Primitive]] = {}
    for module in (jax.lax, primitives):
        for value in vars(module).values():
            if isinstance(value, Primitive):
                held.setdefault(value.name, {})[id(value)] = value
    return {name: next(iter(found.values())) for name, found in held.items() if len(found) == 1}


_PLAIN = (type(None), bool, int, float, complex, str, bytes, np.dtype, np.generic, np.ndarray, enum.Enum,
          type, ShapedArray, jax.sharding.Sharding, jax.sharding.Mesh, jax.sharding.AbstractMesh)
"""Parameter values that hold no program."""


def named_primitives(closed: Jaxpr) -> bool:
    """Check JAX's bindings through nested programs. A parameter of unknown type could itself
    hold a program, so a digest of that body is usable only within this process."""
    bound = _primitives()
    pending: list = [closed]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if isinstance(value, _PLAIN) or id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, Jaxpr):
            for equation in value.jaxpr.eqns:
                if bound.get(equation.primitive.name) is not equation.primitive:
                    return False
                pending.extend(equation.params.values())
        elif isinstance(value, (tuple, list, set, frozenset)):
            pending.extend(value)
        elif isinstance(value, Mapping):
            pending.extend((*value.keys(), *value.values()))
        else:
            return False
    return True


def _primitive_name(primitive) -> str:
    if _primitives().get(primitive.name) is not primitive:
        raise Unstated(f"a primitive jax.lax does not name: {primitive}")
    return primitive.name


def encoded_value(value) -> list:
    """`value` as an entry writes it, its type kept: an integer an integer, a dtype a dtype and a NumPy
    scalar class that class."""
    if value is None or isinstance(value, (bool, int, str)):
        return ["p", value]
    if isinstance(value, float):
        return ["x", value.hex()]
    if isinstance(value, tuple):
        return ["T", [encoded_value(part) for part in value]]
    if isinstance(value, np.dtype):
        return ["d", value.name]
    if isinstance(value, type) and issubclass(value, np.generic):
        return ["c", np.dtype(value).name]
    if isinstance(value, (np.ndarray, np.generic)):
        held = np.asarray(value)
        return ["a" if isinstance(value, np.ndarray) else "g", held.dtype.name, list(held.shape),
                held.tobytes().hex()]
    raise Unstated(f"a value of no stored kind: {type(value).__name__}")


def _value(encoded: list):
    """A value `encoded_value` wrote, checked of its kind's type (`ValueError` otherwise)."""
    kind, *parts = _listed(encoded)
    if kind == "p" and len(parts) == 1 and (parts[0] is None or isinstance(parts[0], (bool, int, str))):
        return parts[0]
    if kind == "x" and len(parts) == 1 and isinstance(parts[0], str):
        return float.fromhex(parts[0])
    if kind == "T" and len(parts) == 1:
        return tuple(_value(part) for part in _listed(parts[0]))
    if kind in ("d", "c") and len(parts) == 1:
        dtype = _dtype(parts[0])
        return dtype if kind == "d" else dtype.type
    if kind in ("a", "g") and len(parts) == 3 and isinstance(parts[2], str):
        dtype, shape = _dtype(parts[0]), _extent(parts[1])
        held = np.frombuffer(bytes.fromhex(parts[2]), dtype).reshape(shape).copy()
        return held if kind == "a" else held[()]
    raise ValueError(f"a value of no stored kind {kind!r}")


def _dtype(name) -> np.dtype:
    """A dtype read from JSON by its name: one of numbers, never of objects."""
    if not isinstance(name, str):
        raise ValueError(f"a dtype named {name!r}")
    dtype = np.dtype(name)
    if dtype.hasobject:
        raise ValueError(f"a dtype {name!r} of objects")
    return dtype
