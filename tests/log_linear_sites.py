"""Log-linear attention's sites its bf16 fast levels are held to fla-core at (row 15787): a bf16 call under
the fast forms that packs no document takes fla's chunked arithmetic for the levels above a 64-token block
(`log_linear._fla_levels`), a port held to its upstream's own code at its dtype (docs/design/testing.md),
fla-core's `chunk_log_linear_attn`. Each site's draw as host arrays (`Site.arrays`), which
tools/log_linear_reference.py hands fla-core on a GPU and records (`RECORDED`), or a GPU tier hands it live
(`fla_block`); Dew's leaves of it (`ruled`), and the truth, fla's naive form in float64 (test_log_linear's
`_masked`, every level).

A recorded site draws the same inputs on every host (`recorded_inputs.normals`), its arithmetic float64 on
the host rounded once (`hosted`).
"""

import dataclasses
import functools
import itertools
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

RECORDED = Path(__file__).resolve().parent / "fixtures" / "fla" / "log_linear_seeded.npz"
"""fla-core's recording at every site (tools/log_linear_reference.py)."""

OPERANDS = ("q", "k", "v", "g", "scales")
"""The operands fla-core's `chunk_log_linear_attn` takes, in its order: queries and keys of one key group
(its forward takes no other), values, a log decay a value head, level weights a value head."""

LEAVES = ("out", "dq", "dk", "dv", "dg", "dscales")
"""A site's leaves: the output, then each operand's gradient under the drawn cotangent."""

ROWS, LENGTH, HEADS, WIDTH, VALUES = 2, 256, 2, 64, 64
"""Two rows of 256 tokens, nine levels (zero to six within a 64-token block, seven and eight above it, fla's
chunked arithmetic), one key group of keys 64 wide serving two value heads 64 wide (fla's kernel's blocks)."""

FLA_SIDE = '''
import sys, numpy as np, torch
from fla.ops.log_linear_attn import chunk_log_linear_attn
given = np.load(sys.argv[1])
load = lambda name, dtype: torch.from_numpy(given[name]).to("cuda", dtype).requires_grad_()
q, k, v = (load(name, torch.bfloat16) for name in ("q", "k", "v"))
g, scales = load("g", torch.float32), load("scales", torch.bfloat16)
o = chunk_log_linear_attn(q, k, v, g, scales)[0]
o.backward(torch.from_numpy(given["dy"]).to("cuda", torch.bfloat16))
leaves = {"q": q, "k": k, "v": v, "g": g, "scales": scales}
np.savez(sys.argv[2], out=o.detach().float().cpu().numpy(),
         **{f"d{name}": leaf.grad.float().cpu().numpy() for name, leaf in leaves.items()})
'''
"""fla-core 0.5.2's `chunk_log_linear_attn` on the operands and cotangent of an npz (fp32 there, each exact in
the dtype it is cast to), unscaled as its kernel takes them and its level weights in the operands' dtype, as
a bf16 model's layer hands them (fla's log_linear_mamba2.py:105-107): its output and every operand's gradient
into another."""


class Site(NamedTuple):
    draw: Callable[[int], dict[str, np.ndarray]]
    """A seed's operands and the output's cotangent, host arrays by name (`OPERANDS`, `dy`)."""
    leaves: tuple[str, ...] = LEAVES

    def arrays(self, seed: int) -> dict[str, np.ndarray]:
        """The seed's draw as host arrays, the recording's inputs."""
        return self.draw(seed)


def _drawn(seed: int) -> dict[str, np.ndarray]:
    """Seed `seed`'s operands and cotangent: unit queries and keys, normal values, a log decay `log sigmoid`
    of a normal past two, level weights about one, a normal cotangent, each float64 on the host rounded once
    to its dtype (bf16, the decay fp32), every normal `recorded_inputs.normals`' of the seed and its place."""
    from recorded_inputs import normals
    from test_recurrence_chunk import hosted, sigmoid, unit

    from dew.nn.kernels.log_linear import levels

    places = itertools.count()

    def normal(shape):
        return normals([15787, seed, next(places)], shape, np.float64)

    q, k = (unit(normal((ROWS, LENGTH, 1, WIDTH))) for _ in range(2))
    v = normal((ROWS, LENGTH, HEADS, VALUES))
    g = np.log(sigmoid(normal((ROWS, LENGTH, HEADS)) + 2.0))
    scales = 1.0 + 0.3 * normal((ROWS, LENGTH, HEADS, levels(LENGTH)))
    dy = normal((ROWS, LENGTH, HEADS, VALUES))
    found = {"q": hosted(q, jnp.bfloat16), "k": hosted(k, jnp.bfloat16), "v": hosted(v, jnp.bfloat16),
             "g": hosted(g), "scales": hosted(scales, jnp.bfloat16), "dy": hosted(dy, jnp.bfloat16)}
    return {name: np.asarray(value) for name, value in found.items()}


def sites() -> dict[str, Site]:
    """Every recorded site by name: one sequence a row."""
    return {"fast levels/one sequence": Site(_drawn)}


def dew_rule(q, k, v, g, scales):
    """Dew's log-linear attention as fla-core's kernel computes it (unscaled), under the fast forms, which
    route a bf16 call's levels above a block to fla's chunked arithmetic (`log_linear._fla_levels`)."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.log_linear import log_linear_attention

    with generation.run_precision(dataclasses.replace(generation.numerics(), forms="fast")):
        return log_linear_attention(q, k, v, g, scales, scale=1.0)


def truth_rule(q, k, v, g, scales):
    """fla's naive log-linear attention, unscaled, every level (test_log_linear's `_masked`)."""
    from test_log_linear import _masked

    from dew.nn.kernels.log_linear import levels

    return _masked(q, k, v, g, scales, range(levels(q.shape[1]))).astype(v.dtype)


def ruled(rule: Callable, arrays: dict, leaves: tuple[str, ...] = LEAVES) -> dict:
    """`rule`'s leaves on a site's arrays (those of `leaves`): its output, and each operand's gradient under
    the drawn cotangent."""
    operands = [jnp.asarray(arrays[name]) for name in OPERANDS]
    out, pull = jax.vjp(rule, *operands)
    grads = pull(jnp.asarray(arrays["dy"]).astype(out.dtype))
    found = {"out": out, **{f"d{name}": grad for name, grad in zip(OPERANDS, grads, strict=True)}}
    return {name: found[name] for name in leaves}


BLOCK = 64
"""The draws a call of fla-core's kernel takes at once (`fla_block`, an interpreter's start a call), their
rows stacked on its batch, each row its own sequence."""


def fla_block(drawn: list) -> list[dict[str, np.ndarray]]:
    """fla-core's own `chunk_log_linear_attn` on a block of draws at once (`FLA_SIDE`, in the interpreter
    `DEW_FLA_PYTHON` names), each `(arrays,)` of a site's draw, their rows stacked: each draw's leaves, the
    block arm of a recording (tools/log_linear_reference.py) and of a GPU tier's live check
    (`upstream_support.UpstreamBlocks`)."""
    from delta_rule_support import fla_run

    arrays = [each for (each,) in drawn]
    found = fla_run(FLA_SIDE, {name: np.concatenate([np.asarray(each[name], np.float32) for each in arrays])
                               for name in (*OPERANDS, "dy")})
    return [{leaf: found[leaf][index * ROWS:(index + 1) * ROWS] for leaf in LEAVES}
            for index in range(len(arrays))]


def the_fast_levels_are_as_exact_as_fla(site: str, *, live: bool = False) -> None:
    """Dew's bf16 log-linear attention under the fast forms (`dew_rule`) on par from float64 with fla-core's
    own kernel at `site`'s declared seeds (check 1), its output and every operand's gradient, the truth fla's
    naive form in float64 (`truth_rule`): recorded fla-core (`RECORDED`), or, `live`, fla-core run on a GPU
    tier's GPU (`fla_block`), at the seeds the recording declares."""
    from recurrence_matrix import UPSTREAM_SEEDS
    from reference_error import as_given, assert_as_exact, declared_seeds, indexed_recording, recording
    from upstream_support import upstream_arm

    found = sites()[site]
    seeds, leaves = declared_seeds(RECORDED)[site], found.leaves
    truth = jax.jit(functools.partial(ruled, truth_rule, leaves=leaves))
    dew = jax.jit(functools.partial(ruled, dew_rule, leaves=leaves))
    label = f"log-linear attention's bf16 fast levels against fla, {site}"
    if live:
        arm, drawn = upstream_arm(fla_block, lambda seed: (found.arrays(seed),), BLOCK, most=UPSTREAM_SEEDS)
        assert_as_exact(dew, arm, drawn, label, seeds=seeds, truth_fn=truth)
        return
    draw, recorded, held_truth = indexed_recording(recording(RECORDED), site, seeds, inputs_of=found.arrays,
                                                   leaves=leaves, truth_fn=truth)

    def run(index, arrays):
        del index
        return dew(arrays)

    assert_as_exact(run, as_given(recorded), draw, label, seeds=seeds, truth_fn=as_given(held_truth))
