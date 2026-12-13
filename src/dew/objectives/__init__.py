"""Objectives and their shared parts, each imported from its module when first used, so importing one of
the package's modules, or a name from one, reaches only what that module imports."""

from typing import TYPE_CHECKING

from dew._exports import lookup as _lookup

if TYPE_CHECKING:  # written from _EXPORTS (tools/gen_exports.py)
    from dew.objectives.base import (
        Aux,
        EMASpec,
        Exponentiated,
        Moments,
        Objective,
        Pooled,
        Prediction,
        Ratio,
        Shown,
        Step,
        Summed,
        Weighted,
    )
    from dew.objectives.distillation import DistillationObjective
    from dew.objectives.refinement import RefinementLoss

_EXPORTS = {
    "Aux": "dew.objectives.base",
    "EMASpec": "dew.objectives.base",
    "Exponentiated": "dew.objectives.base",
    "Moments": "dew.objectives.base",
    "Objective": "dew.objectives.base",
    "Pooled": "dew.objectives.base",
    "Prediction": "dew.objectives.base",
    "Ratio": "dew.objectives.base",
    "Shown": "dew.objectives.base",
    "Step": "dew.objectives.base",
    "Summed": "dew.objectives.base",
    "Weighted": "dew.objectives.base",
    "DistillationObjective": "dew.objectives.distillation",
    "RefinementLoss": "dew.objectives.refinement",
}
__getattr__, __dir__ = _lookup(__name__, _EXPORTS)

__all__ = [
    "Aux",
    "DistillationObjective",
    "EMASpec",
    "Exponentiated",
    "Moments",
    "Objective",
    "Pooled",
    "Prediction",
    "Ratio",
    "RefinementLoss",
    "Shown",
    "Step",
    "Summed",
    "Weighted",
]
