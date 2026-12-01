"""A compile gate's assembler evidence (`compile_evidence`) is kept by what decides it and read back
unchanged: ptxas and nvdisasm run once for a kernel's PTX, target, mode and tools, and again for any change of
them."""

import stat
from pathlib import Path

import compile_evidence


def tool(directory: Path, name: str, said: str) -> Path:
    """An executable `name` that says `said` of its version, as ptxas and nvdisasm do (`--version`)."""
    path = directory / name
    path.write_text(f"#!/bin/sh\necho '{said}'\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_a_kernels_evidence_is_made_once_kept_and_made_again_for_any_change_of_what_decides_it(
        tmp_path, monkeypatch, cache_worker):
    """A run that may write keeps the evidence it made (ptxas's report, the cubin, the listing, a refusal's
    report among them); a later run, writing or only reading, reads it back byte for byte without assembling;
    a change of the PTX, the target, the mode or either tool's version is another key, assembled afresh; a run
    with no cache configured assembles each time."""
    url, stored, _ = cache_worker
    monkeypatch.setenv("DEW_XLA_CACHE_URL", url)
    monkeypatch.setenv(compile_evidence.WRITE_TOKEN, "token")
    compile_evidence.version.cache_clear()
    ptxas, nvdisasm = tool(tmp_path, "ptxas", "ptxas 12.9.86"), tool(tmp_path, "nvdisasm", "nvdisasm 13.0")
    made: list[str] = []

    def assembled(ptx: str) -> compile_evidence.Evidence:
        made.append(ptx)
        return (compile_evidence.Evidence(f"ptxas info: Used 128 registers ({ptx})",
                                          b"\x7fELF" + ptx.encode(), f"listing of {ptx}")
                if "refused" not in ptx
                else compile_evidence.Evidence("ptxas error: out of resources", None, None))

    def read(ptx: str, arch: str = "sm_90a", relocatable: bool = True,
             disassembler: Path | None = nvdisasm) -> compile_evidence.Evidence:
        return compile_evidence.evidence(compile_evidence.key(ptx, arch, relocatable, ptxas, disassembler),
                                         lambda: assembled(ptx))

    first, refused = read(".entry a {}"), read(".entry refused {}")
    assert made == [".entry a {}", ".entry refused {}"] and len(stored) == 2
    monkeypatch.delenv(compile_evidence.WRITE_TOKEN)
    monkeypatch.setenv(compile_evidence.READ_TOKEN, "token")
    assert (read(".entry a {}"), read(".entry refused {}")) == (first, refused)
    assert len(made) == 2
    read(".entry b {}")
    read(".entry a {}", arch="sm_100a")
    read(".entry a {}", relocatable=False)
    read(".entry a {}", disassembler=None)
    assert len(made) == 6
    tool(tmp_path, "ptxas", "ptxas 13.0.48")
    compile_evidence.version.cache_clear()
    read(".entry a {}")
    assert len(made) == 7
    monkeypatch.delenv("DEW_XLA_CACHE_URL")
    read(".entry a {}")
    read(".entry a {}")
    assert len(made) == 9


def test_a_kept_body_of_another_form_is_remade_and_a_kept_refusal_stays_one(
        tmp_path, monkeypatch, cache_worker):
    """A kept body not of the store's whole form is a miss, its evidence made again and kept over it: no cubin
    key, a cubin that is not strict base64 or not a string, a listing that is not a string, a listing beside a
    refusal, a body that is not an object; a kept refusal (its cubin null) is read back as the refusal it is,
    never made again into a take (14494). What the assembler raises is the gate's, never a miss."""
    import json

    import pytest

    url, _, _ = cache_worker
    monkeypatch.setenv("DEW_XLA_CACHE_URL", url)
    monkeypatch.setenv(compile_evidence.WRITE_TOKEN, "token")
    take = compile_evidence.Evidence("ptxas info: Used 96 registers", b"\x7fELF", "listing")
    made: list[str] = []

    def assembled() -> compile_evidence.Evidence:
        made.append("made")
        return take

    good = {"schema": compile_evidence.SCHEMA, "text": "ptxas info", "cubin": "f0VMRg==",
            "listing": "listing"}
    malformed = [{key: value for key, value in good.items() if key != "cubin"},
                 {**good, "cubin": "not base64!"}, {**good, "cubin": 7}, {**good, "listing": ["listing"]},
                 {**good, "cubin": None}, ["a", "list"]]
    for index, body in enumerate(malformed):
        key = compile_evidence.PREFIX + f"malformed-{index}"
        compile_evidence.records.written(key, "token", json.dumps(body).encode())
        assert compile_evidence.evidence(key, assembled) == take and len(made) == index + 1
        assert compile_evidence.evidence(key, assembled) == take and len(made) == index + 1
    refusal = compile_evidence.PREFIX + "refusal"
    compile_evidence.records.written(refusal, "token", json.dumps(
        {"schema": compile_evidence.SCHEMA, "text": "ptxas error: out of resources", "cubin": None,
         "listing": None}).encode())
    assert compile_evidence.evidence(refusal, assembled) == compile_evidence.Evidence(
        "ptxas error: out of resources", None, None) and len(made) == len(malformed)

    class Unassembled(Exception):
        """What the assembler raised."""

    def broken() -> compile_evidence.Evidence:
        raise Unassembled

    with pytest.raises(Unassembled):
        compile_evidence.evidence(compile_evidence.PREFIX + "unmade", broken)
