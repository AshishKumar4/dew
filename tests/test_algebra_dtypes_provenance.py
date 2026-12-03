"""Per-term e-graph dtype pricing (rows 12974, 13033), structural body-cache equation provenance (row 13020),
guarded reuse hoisting over softmax and standalone roots (M-DC-14), and missing-DebugInfo hygiene."""

from __future__ import annotations

import numpy as np


def _rows(seed: int, *shapes: tuple[int, ...]) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    return tuple(rng.standard_normal(shape).astype(np.float32) for shape in shapes)


