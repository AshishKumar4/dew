"""A run's numerics as its trainer reads them over the modules it trains (`numerics_read`): the compute
the modules state as their own (`stated_compute`), and where they establish none, what a run config's record
states of its model's dtypes (`Stated`)."""

from __future__ import annotations

import dataclasses
import logging
from typing import NamedTuple

import jax.numpy as jnp
from flax import linen
from jax.typing import DTypeLike

from dew.nn.numerics import Numerics
from dew.objectives.base import Objective

_log = logging.getLogger(__name__)


class Stated(NamedTuple):
    """What a run's record states of its model's dtypes that its trainer reads off no module (`Trainer`'s
    `_stated`, `dew.config.RunConfig.built`): the compute dtype it records (`RunConfig.compute_dtype`) and
    whether it states the parameters' storage (its model's `param_dtype`)."""

    compute: str
    stored: bool


class NumericsRead(NamedTuple):
    """A trainer's numerics as `numerics_read` resolves them over its objective."""

    numerics: Numerics
    """What every program it traces runs under, and its checkpoints record."""
    scaled: bool
    """Whether it scales its loss dynamically."""
    drawn: str | None
    """The dtype it stores the parameters it draws fresh in; None, each as its module draws it."""
    masters: Numerics | None
    """The numerics whose `dtypes.params` a loaded parameter stored narrower widens to where `drawn` names
    none (`dew.state.drawn_in`); None, float32."""


def _computes[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> set[str | None]:
    """The compute dtypes the modules `objective` trains state as their own (a Flax module's `dtype` field),
    None for each that states none (Flax's None, its compute inferred from its inputs and parameters
    together, or a module that takes no dtype, computing as it is written)."""
    return {jnp.dtype(dtype).name if (dtype := _own(entry.module, "dtype")) is not None else None
            for entry in objective.program_key() if entry.trained}


def stated_compute[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> str | None:
    """The one compute dtype every module `objective` trains states as its own (`_computes`): a model
    computes in the dtype it was built with, a field of its own no trainer sets. None where one states none,
    or they state several: no reading of a module's own fields establishes what its submodules compute in."""
    stated = _computes(objective)
    return next(iter(stated)) if len(stated) == 1 else None


def _own(module: linen.Module, name: str) -> DTypeLike | None:
    """The dtype `module` states in its own field `name` (`dtype`, `param_dtype`); None where it states
    none."""
    return next((getattr(module, field.name) for field in dataclasses.fields(module) if field.name == name),
                None)


def numerics_read[LossT, EffectsT](objective: Objective[LossT, EffectsT], numerics: Numerics,
                                   recorded: Stated | None = None) -> NumericsRead:
    """A trainer's `numerics` (`Trainer`'s) over `objective` (`NumericsRead`), the one resolution of a run's
    numerics, a run config's among them (`dew.config.RunConfig.trained_numerics`).

    Where every module `objective` trains states one compute dtype as its own (`stated_compute`), a field of
    the model no trainer sets, the numerics compute in it, named as JAX names it (`'f4'` is `float32`, as a
    resume compares it), winning where they state another (said, as a run config's model stating its own
    dtype wins). Where they state none or several (a wrapper's None, a head beside a backbone stating its
    own), no compute is established: the programs run under the numerics as given, the loss scaled at the
    compute the modules that state one agree on (the numerics' own where none agree). Either way every fresh
    parameter is stored as the numerics store it (`dtypes.params`) wherever a module stores its own
    otherwise or states none (a wrapper's, whose submodules draw as they are written), and a loaded one
    widens to it. A run config's record of its model's dtypes (`recorded`), read where no compute is
    established, keeps what its trainer read before its numerics reached it: the loss scaled at the
    record's compute, each module drawing its fresh parameters itself where the record states their
    storage, else unless the numerics store them other than Flax's float32 (`Numerics.drawn_dtype`), and a
    loaded parameter widened to float32 or what is drawn."""
    stated = stated_compute(objective)
    if stated is None and recorded is not None:
        compute, stored = recorded
        drawn = None if stored else numerics.drawn_dtype()
        return NumericsRead(numerics, numerics.scales_loss(compute), drawn, None)
    if stated is None:
        agreed = _computes(objective) - {None}
        scaled = numerics.scales_loss(next(iter(agreed)) if len(agreed) == 1 else None)
    else:
        if jnp.dtype(numerics.dtypes.compute).name != stated:
            _log.info("the model computes in %s, the dtype its modules state, not its numerics' %s: its loss "
                      "scale and its programs read %s", stated, numerics.dtypes.compute, stated)
        numerics = dataclasses.replace(numerics, dtypes=dataclasses.replace(numerics.dtypes, compute=stated))
        scaled = numerics.scales_loss()
    owned = [_own(entry.module, "param_dtype") for entry in objective.program_key() if entry.trained]
    drawn = numerics.dtypes.params if None in owned else numerics.drawn_dtype(
        [dtype for dtype in owned if dtype is not None])
    return NumericsRead(numerics, scaled, drawn, numerics)
