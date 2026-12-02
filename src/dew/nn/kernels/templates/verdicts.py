"""The keys a launch's stored certification verdict and a stored launch decision are read and written by
(`tuning.stored_verdict`, `tuning.store_verdict`): each states what decides the verdict or decision in the
installation's sealed frame, so a store holds no verdict another compile would give otherwise. A launch's
verdict is keyed before it traces (`launch_key`), once its traced program is captured (`captured_key`) and
once it has lowered (`lowered_key`); `report.certified` reads and writes them."""

import dataclasses
import hashlib
import json
from collections.abc import Callable, Hashable

from dew._code import provenance_code
from dew.nn.kernels import generation
from dew.nn.kernels.templates import assemblers
from dew.nn.kernels.templates.assembled import Binary

CERTIFYING = "dew.nn.kernels.templates.report"
"""The module whose code certifies a launch (`report.certified`): an edit of it keys every verdict and
decision afresh, beside the op's own modules (`provenance_code`)."""


def verdict_target(device) -> str:
    """The compile target whose verdicts a certification on `device` stores and reads
    (`tuning.stored_verdict`): its generation (`generation.device_target`), which names what the assembler
    builds a launch's kernels for, the verdict's one hardware input. An H100, a GH200 and a compile-only H100
    share sm90's, so a build certifying for a compile-only GPU stores the verdicts a run on its GPU reads,
    where by GPU model a GH200's run read none of them (row 6717)."""
    return generation.device_target(device).generation


def lowered_key(calls) -> str | None:
    """What decides a lowered launch's certification on a GPU model, as its stored verdict's key once it has
    lowered (`tuning.stored_verdict`): each Mosaic GPU and Pallas-Triton kernel it compiles, by its name, its
    IR's digest and its config, the installed JAX, jaxlib and CUDA plugins, whose compiler assembles them (the
    Pallas lowering cache's seal), the assemblers of its kernels' kinds (`assemblers.named`: another ptxas's
    spills and serialized products are another verdict, row 10782), and the environment a
    kernel's compile reads (that cache's policy); the store's file names the GPU model. Its kernels decide its
    verdict, not the Dew tree that lowered them: a tree whose own key (`launch_key`) finds none, an edit's
    anywhere outside them, lowers the launch and reads its verdict, compiling nothing (row 8650: 23 of an
    edited tree's 51 seconds certifying a hybrid decoder's step ahead, FS-8650-SPLIT). None where the
    installation has no seal, its kernels' IR read and hashed for none (row 12009), or an assembler is
    unknown."""
    def stated() -> tuple | None:
        kernels = sorted((call.kind, call.name, hashlib.sha256(call.ir).hexdigest(), call.config)
                         for call in calls if call.kind in ("mosaic_gpu", "triton"))
        if (assembling := assemblers.named({kind for kind, *_ in kernels})) is None:
            return None
        return "lowered", assembling, _fields(), kernels

    return sealed_key(stated)


def stored_key(provenance: frozenset[str] | None, *fields) -> str | None:
    """What decides a stored launch decision (`attention_mosaic_derivation._choice_key`) for a compile
    target before it traces: its code (`dew._code.provenance_code`: an edit of it invalidates the stored
    entry), the installed JAX, jaxlib and CUDA plugins, whose Mosaic GPU and XLA lower and compile it (the
    Pallas lowering cache's seal of them), caller-specific `fields`, and the environment a kernel's lowering
    and compile read (that cache's policy). None where the installation has no seal (an edited or a source
    install of JAX), whose code no key states: decisions are not stored."""
    return sealed_key(lambda: (provenance_code(CERTIFYING, provenance), *fields))


def sealed_key(stated: Callable[[], tuple | None]) -> str | None:
    """A stored decision's key in the installation's sealed frame, the one owner of it (`stored_key`'s, a
    verdict's, row 11653): what `stated()` gives (its head, its code's provenance or what names its kind,
    then its fields) beside the installed JAX, jaxlib and CUDA plugins (the Pallas lowering cache's seal of
    them) and the environment a kernel's lowering and compile read (that cache's policy); None where the
    installation has no seal, `stated` called only where it has one (row 12009), or where `stated` gives
    None."""
    from jax._src.pallas.mosaic_gpu.lowering_cache import _keyed_environment
    from jax._src.pallas.mosaic_gpu.lowering_cache_seal import seal

    installed = seal().digest
    if installed is None or (state := stated()) is None:
        return None
    head, *fields = state
    keyed = [head, installed.hex(), *fields, _keyed_environment()]
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


def launch_key(identity: str, config: Hashable, reverse: bool, provenance: frozenset[str] | None,
               target: str) -> str | None:
    """What decides a launch's certification for a compile target (`verdict_target`'s `target`,
    `tuning.stored_verdict`) before it traces: its code's provenance, as a stored decision's
    (`stored_key`), what a stored verdict states (`_fields`), and a CUDA target's assemblers of
    either kind of kernel its launch may compile (`assemblers.named`); another target's names none, a TPU's
    read on an install with no Mosaic GPU binding. Each is read only where the installation is sealed; None
    where it is not or an assembler is unknown."""
    return sealed_key(lambda: _assembled(target, identity, config, reverse, provenance))


def captured_key(identity: str, program: str, config: Hashable, reverse: bool,
                 provenance: frozenset[str] | None, target: str) -> str | None:
    """`launch_key` of a launch's call as its trace made it (`program`, the fingerprint of its captured
    program, `tuning_evidence.fingerprint`) beside its identity: the key a hooked launch's verdict is read by
    before it lowers, the program its hooks compute at the launch's own tiles, where its identity traces them
    at a probe's (row 14179)."""
    launch = (identity, "captured", program)
    return sealed_key(lambda: _assembled(target, launch, config, reverse, provenance))


def _assembled(target: str, launch, config: Hashable, reverse: bool,
               provenance: frozenset[str] | None) -> tuple | None:
    """A launch's verdict's stated fields for a compile target (`launch_key`, `captured_key`): None where an
    assembler is unknown."""
    from dew.nn.kernels.tuning import encoded

    kinds = ("mosaic_gpu", "triton") if generation.capability(target) else ()
    if (assembling := assemblers.named(kinds)) is None:
        return None
    return provenance_code(CERTIFYING, provenance), assembling, _fields(), launch, encoded(config), reverse


def _fields() -> list[str]:
    """What a stored verdict states of a kernel, its `Binary`'s fields: a field added keys every verdict
    afresh, where one stored before it decoded without it (row 11796: `Binary.spilled`)."""
    return [field.name for field in dataclasses.fields(Binary)]
