"""What a price and a held choice read where they run, beside their own inputs: the device a price is for
(`target`) and the setting a held kernel decision and a portable walk key on (`context`). Read by their
callers: the device a process resolves and the numerics it runs under are inputs."""

from __future__ import annotations

import jax

from dew.nn.kernels import generation, targets
from dew.nn.kernels.targets import GpuTarget


def target(named: str | None = None) -> GpuTarget:
    """The device a price is for: the one `named` names, else the process's (`generation.priced_target`)."""
    return generation.priced_target(named)


def context() -> tuple:
    """What a held decision reads where it runs beside its own inputs (`options.choice_context`, a portable
    walk's trace, `recurrence_mainloop.walk_once`): forms traced under one abstract mesh hold its avals in
    their literals (a sharded step's bound under a local one's mesh refused to lower), and are priced
    for one target's pricing facts (`targets.pricing_key`), under one run's numerics and precision, with
    64-bit values on or off, and under each of JAX's promotion modes (rank and dtype): what a
    trace may read of JAX's numerics, not the device a trace is assumed for (its capacity
    priced apart, `targets.pricing_key`).
    The collections a trace records into (`dew._cache.RECORDING`'s, keyed on their identities) are not part
    of this key: they are new in each lowering, which would choose again and grow the cache without end."""
    return (jax.sharding.get_abstract_mesh(), targets.pricing_key(target()), generation.numerics(),
            jax.config.jax_default_matmul_precision, jax.config.jax_enable_x64,
            jax.config.jax_numpy_rank_promotion, jax.config.jax_numpy_dtype_promotion)
