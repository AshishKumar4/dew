#!/usr/bin/env python3
"""The recording log-linear attention's bf16 fast levels are held to (tests/log_linear_sites.py, row 15787):
fla-core's own `chunk_log_linear_attn` on a CUDA GPU (`log_linear_sites.fla_block`, the interpreter
`DEW_FLA_PYTHON` names, `log_linear_sites.BLOCK` draws a call), output and every gradient, at each site's
seeded draws, which are host arrays the test draws again (`Site.arrays`), fla's naive form in float64 the
truth (`log_linear_sites.truth_rule`), recorded as a summary (`record_case(..., summary=True)`), its count
sized on the recorded reference (`seeds_for`).

    PYTHONPATH=src:tests:tools python tools/log_linear_reference.py <fla python> [<site>...]

on a GPU, `<fla python>` the "fla" cohort's interpreter (tools/reference_releases.py) serving the tier's
release of fla-core (`recurrence_matrix.tier_release`, 0.5.2), refused otherwise; every site of
`log_linear_sites.sites()` where none is named. What lands is tests/fixtures/fla/log_linear_seeded.npz
(`log_linear_sites.RECORDED`).
"""

import os
import subprocess
import sys
import time

COHORT = "fla"
"""The reference releases this tool runs against (tools/reference_releases.py)."""


def answers(site):
    """fla-core's kernel on `site`'s draws (`fla_block`), a block of draws a call from the draw asked, one
    block's answers held at a time (`upstream_support.UpstreamBlocks`), its `draw` the site's own."""
    from log_linear_sites import BLOCK, fla_block
    from matrix_reference import BlockAnswers
    from upstream_support import UpstreamBlocks

    return BlockAnswers(UpstreamBlocks(fla_block, lambda seed: (site.arrays(seed),), BLOCK, bounded=True))


def recorded(name: str) -> dict:
    """Site `name`'s summary recording: fla-core's answer on each seed's draw (`answers`) and fla's naive
    form in float64 the truth."""
    import functools

    import jax
    import numpy as np
    from log_linear_sites import ruled, sites, truth_rule
    from recorded_references import record_case
    from reference_error import widened

    site = sites()[name]
    answer = answers(site)
    exact = jax.jit(functools.partial(ruled, truth_rule, leaves=site.leaves))

    def evaluate(inputs):
        with jax.enable_x64(new_val=True):
            truth = exact(widened(inputs))
        return answer(inputs), {leaf: np.asarray(value, np.float64) for leaf, value in truth.items()}

    return record_case(name, answer.draw, evaluate, store_inputs=False, summary=True)


def fla_release(python: str) -> tuple[str, str]:
    """`python`'s fla-core release and its CUDA device, read before any GPU time is spent."""
    found = subprocess.run([python, "-c", "from importlib.metadata import version; import torch; "
                            "print(version('fla-core'), torch.cuda.get_device_name())"],
                           capture_output=True, text=True, check=True)
    version, device = found.stdout.strip().split(maxsplit=1)
    return version, device


def main() -> None:
    """The recording of each named site (every site where none is named), saved as
    `log_linear_sites.RECORDED`."""
    from fetched_fixtures import save
    from log_linear_sites import RECORDED, sites
    from recorded_references import provenance
    from recurrence_matrix import tier_release

    python, *names = sys.argv[1:]
    os.environ["DEW_FLA_PYTHON"] = python
    version, device = fla_release(python)
    # The release a replay holds the recording to, checked before any GPU time is spent.
    if version != tier_release(COHORT):
        raise SystemExit(f"{python} serves fla-core {version}; the tier's reference is "
                         f"{tier_release(COHORT)}")
    stored = {}
    for name in names or list(sites()):
        began = time.perf_counter()
        stored.update(recorded(name))
        print(f"{name}: recorded in {time.perf_counter() - began:.0f} s", flush=True)
    stored["provenance"] = provenance(
        "fla-core", version, device,
        "PYTHONPATH=src:tests:tools python tools/log_linear_reference.py <fla python> [<site>...]",
        truth="fla's naive log-linear attention (tests/test_log_linear.py's `_masked`) in float64 on the GPU")
    written = save(RECORDED, stored, reference=f"fla-core {version}", license="MIT")
    print(f"wrote {written}", flush=True)


if __name__ == "__main__":
    main()
