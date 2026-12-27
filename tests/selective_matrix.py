"""The selective scan's check-1 matrix: Mamba's selective scan on its Rime kernel on par with recorded
mamba_ssm.

Its cells run generation.CHOICES' `selective_scan`: each recorded case (tools/mamba_selective_reference.py's
`SEEDED_CASES`: bf16 and fp32 operands as the mixer hands them, each regime of the decays and steps, packed
documents, 4096 tokens) through the scan's selector with the Rime kernel named, under the run's fast forms,
its output and every input's gradient held to recorded mamba_ssm's on the case's declared draws (check 1):
the kernel sums at mamba_ssm's rounding, which the portable scan compensates past, so the upstream's own
numbers are its reference. What it serves is the selector's (`recurrence_selective.SELECTIVE`).
"""

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
from kernel_matrix import AXES, matrix_cell, ran_alone
from reference_error import as_given, assert_as_exact, declared_seeds, indexed_recording, recording
from selective_support import SEEDED_CASES, selective_draw, selective_xla

from dew.nn.kernels import generation, recurrence_selective
from dew.nn.mixers.mamba import selective_scan as portable

CHOICES = frozenset({recurrence_selective.SELECTIVE.choice})
"""The generation.CHOICES entries the family's cells run (row 184)."""

KERNELS = {recurrence_selective.SELECTIVE.choice: frozenset({recurrence_selective.RIME_SELECTIVE.name})}
"""The kernels each choice's cells run under test (row 4513): Rime's walk."""

SHARDED_SEEDS = 8
"""The per-shard cells' declared draws (check 1, `sharded.assert_runs_per_shard`)."""

SEEDED = Path(__file__).resolve().parent / "fixtures" / "mamba" / "selective_mamba_ssm_seeded.npz"
"""The recorded mamba_ssm calls (tools/mamba_selective_reference.py)."""


@functools.cache
def _taken(case: tuple[tuple[str, str], ...]) -> bool:
    """Whether the scan's selector, deciding (no kernel named), gives `case`'s recorded call Rime's walk under
    its generation, traced (`jax.eval_shape`) as the cell runs it."""
    named = dict(case)
    *_, dtype, _ = SEEDED_CASES[named["case"]]
    scan = functools.partial(recurrence_selective.selective_scan, portable=portable)
    arrays = selective_draw(0, named["case"])
    with generation.assumed(named["generation"]), generation.routes() as found:
        jax.eval_shape(functools.partial(selective_xla, dtype=jnp.dtype(dtype), scan=scan), arrays)
    return any(route.choice in CHOICES and route.kernel in KERNELS[route.choice] for route in found)


def supported(case: dict[str, str]) -> bool:
    """Whether the scan's selector serves `case` on its GPU (tests/kernel_matrix.py, `_taken`)."""
    return _taken(tuple(case.items()))


def as_exact_as_mamba_ssm(case: str):
    """`case` of the recording through the scan's selector with Rime's walk named, under the run's fast forms,
    its operands in the case's dtype: the output and every input's gradient on par with recorded mamba_ssm on
    the case's declared draws, mamba_ssm's own distance from float64 at the same inputs the bound (check 1),
    the truth Dew's float64 portable scan, which the recorder held to the oracle at every seed. A GPU cell
    (tests/test_gpu_recurrence.py), the walk compiled."""
    stored = recording(SEEDED)
    seeds = declared_seeds(SEEDED)[case]
    dtype = jnp.dtype(str(stored[f"{case}.dtype"]))
    draw, reference, truth = indexed_recording(
        stored, case, seeds, inputs_of=functools.partial(selective_draw, case=case),
        truth_fn=jax.jit(selective_xla))
    scan = functools.partial(recurrence_selective.selective_scan, portable=portable)

    def run(index, arrays):
        del index
        with generation.chosen(selective_scan="rime"):
            return selective_xla(arrays, dtype, scan=scan)

    assert_as_exact(jax.jit(run), as_given(reference), draw,
                    f"Rime's selective walk against mamba_ssm, {case}", seeds=seeds, truth_fn=as_given(truth))


CASES = (
    ('sm90', 'bf16'),
    ('sm90', 'fp32'),
    ('sm90', 'decays-near-one'),
    ('sm90', 'decays-near-zero'),
    ('sm90', 'saturated-steps'),
    ('sm90', 'documents'),
    ('sm90', 'long'),
    ('sm80', 'bf16'),
    ('sm80', 'fp32'),
    ('sm80', 'decays-near-one'),
    ('sm80', 'decays-near-zero'),
    ('sm80', 'saturated-steps'),
    ('sm80', 'documents'),
    ('sm80', 'long'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the selector serves
(`kernel_matrix.covering("selective_scan")`, regenerated where the axes or the selector's support change)."""


@matrix_cell("selective_scan", CASES)
def a_selective_scan_is_as_exact_as_mamba_ssm(case: tuple[str, ...]) -> None:
    """`case`'s recorded call on its GPU on Rime's walk, on par with recorded mamba_ssm (check 1,
    `as_exact_as_mamba_ssm`). Its routes are its family's (`CHOICES`)."""
    named = dict(zip(AXES["selective_scan"], case, strict=True))
    with generation.routes() as found:
        as_exact_as_mamba_ssm(named["case"])
    ran_alone(found, (recurrence_selective.SELECTIVE.choice, recurrence_selective.RIME_SELECTIVE.name),
              CHOICES, kept=())


def per_shard(choice: str, kernel: str) -> dict:
    """`kernel`'s per-shard cells (`sharded.Shard`, tests/test_per_shard.py): the recorded `documents` call
    (two rows of packed documents, fp32) through the scan's entry (`recurrence_selective.selective_scan`) over
    its rows a two-device mesh splits as data or
    fsdp parallelism does, the decays and skip whole (B and C serve every channel, so the channels stay
    whole): its output and every operand's gradient on par with one device's from the portable scan in
    float64."""
    from jax.sharding import PartitionSpec
    from reference_error import with_gradients
    from selective_support import starts_of
    from sharded import Shard

    del choice, kernel
    scan = functools.partial(recurrence_selective.selective_scan, portable=portable)
    names = ("x", "dt", "A", "B", "C", "D", "dy")

    def draw(seed: int):
        arrays = selective_draw(seed, "documents")
        return (*(jnp.asarray(arrays[name]) for name in names), starts_of(arrays))

    def stepped(over):
        def call(x, dt, a, b, c, skip, dy, starts):
            def scanned(*operands):
                return over(*operands, None, starts)[0]
            return with_gradients(scanned)(x, dt, a, b, c, skip, dy)
        return call

    def specs(axis: str):
        rows, whole = PartitionSpec(axis), PartitionSpec()
        return lambda mesh: [rows, rows, whole, rows, rows, whole, rows, rows]

    return {axis: Shard(stepped(scan), draw, specs(axis), stepped(portable), SHARDED_SEEDS, axis)
            for axis in ("data", "fsdp")}
