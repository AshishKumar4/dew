"""What a derivation and a price read where they run, beside their own inputs (docs/design/algebra.md §6.9):
the device a price is for (`target`) and the setting a derivation keys its forms by (`context`). Read by
their callers and handed to the derivation (`dew.algebra.derive`), whose stored entries key the values
read, never this module's code: the device a process resolves and the numerics it runs under are inputs."""

from __future__ import annotations

import jax

from dew._cache import ALGEBRA
from dew.algebra import cost
from dew.nn.kernels import generation
from dew.nn.kernels.targets import GpuTarget


def target(named: str | None = None) -> GpuTarget:
    """The device a price is for: the one `named` names, else the algebra pass's (`program.passes`'s
    target), else the process's own or the one it assumes (`generation.gpu_target`: a GPU no row names its
    family's and its runtime's facts); a process of no accelerator prices as the interpreted templates'
    target (`generation.interpreted_target`: an H100's, or the device an interpreted check assumes), as the
    gate lowers for."""
    named = named or ALGEBRA.value.target
    if named is None and generation.backend() not in ("gpu", "tpu"):
        return generation.interpreted_target()
    return generation.gpu_target(named)


def context() -> tuple:
    """What a derivation reads where it runs beside its declaration and shapes, the key of every derivation a
    declaration holds (`walks.derive`'s forms, beside the rule sets its numerics admit,
    `rules.admitted_key`; `scan.derive_scan`'s carry splits): forms traced under one abstract mesh hold its
    avals in their literals (a sharded step's bound under a local one's mesh refused to lower), and are priced
    for one target's pricing facts (`cost.pricing_key`), under one run's numerics and precision, with 64-bit
    values on or off, and under each of JAX's promotion modes (rank and dtype): what a
    declaration's trace may read of JAX's numerics, not the device a trace is assumed for (its capacity
    priced apart, `cost.pricing_key`).
    The extractor oracle may be on or off (`Passes.checked`), its solves and an exact extraction's under its
    options (`Passes.oracle`, the solver's versions fixed in a process), and the pass may leave out a
    registered set of rules (`Passes.without`, a receipt's arm, which shares no derivation or recognition
    with another arm).
    The collections a trace records into (`dew._cache.RECORDING`'s, keyed on their identities) are not part
    of this key: they are new in each lowering, which would derive again and grow the cache without end."""
    return (jax.sharding.get_abstract_mesh(), cost.pricing_key(target()), generation.numerics(),
            jax.config.jax_default_matmul_precision, jax.config.jax_enable_x64,
            jax.config.jax_numpy_rank_promotion, jax.config.jax_numpy_dtype_promotion, ALGEBRA.value.checked,
            ALGEBRA.value.oracle, ALGEBRA.value.without, ALGEBRA.value.dev)


def accurate() -> bool:
    """Whether the run's forms are the accurate ones (`numerics.Numerics.forms`, which `context` keys): the
    arithmetic past the references' own (a recurrence's compensated decays and replayed adjoint, its token
    scan kept where a fast form matches, exact range proofs) is theirs alone, the fast forms (the default)
    the references' own."""
    return generation.numerics().forms == "accurate"
