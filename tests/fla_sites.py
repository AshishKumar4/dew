"""The recurrences' sites Dew's chunked op is held to fla at: each site's draw, the tests' own operands and
cotangents as a dict of host arrays (`arrays`), which tools/fla_gdn_reference.py hands fla-core on a GPU and
records (tests/fixtures/fla/gdn_seeded.npz), and the rule's hooks.

- `lightning`: lightning attention's bf16 draws (fla-core's `chunk_simple_gla`, `LIGHTNING`).
- `rwkv6/<dtype>/<layout>`: RWKV6's recurrence (`RWKV6`: a decay a key dimension, read before its update,
  its own write weighed), test_recurrence_chunk's draws of one sequence and of packed documents, against
  fla-core's `chunk_rwkv6`.
"""

import dataclasses
import functools
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import recurrence
from dew.nn.kernels.recurrence_chunk import Chunk

RECORDED = Path(__file__).resolve().parent / "fixtures" / "fla" / "gdn_seeded.npz"
"""fla-core's recording at every site of its delta rules and RWKV6 (tools/fla_gdn_reference.py)."""

SIMPLE_RECORDED = Path(__file__).resolve().parent / "fixtures" / "fla" / "simple_gla_seeded.npz"
"""fla-core's recording at every site of its simple GLA (`simple_gla`), recorded after `RECORDED`'s sites
under a provenance of its own (its truth fla's naive simple GLA), so a site added to one recording leaves the
other's pinned recording as it stands."""


def simple_gla(hooks) -> bool:
    """Whether fla-core's simple GLA runs a site's form: no delta rule under a decay a head, a write gate on
    its keys where the form has one (`chunk_simple_gla`; lightning attention's has none)."""
    return not hooks.delta and hooks.decay == 'scalar' and not hooks.rated


LEAVES = ("out", "final", "dq", "dk", "dv", "dg", "dbeta", "dh0")
"""A recorded site's leaves: the output and final memory, then each operand's gradient."""

OWN_LEAVES = ("out", "final", "dq", "dk", "dv", "dg", "down", "dh0")
"""A site's leaves whose readout weighs its own write and reads no write gate (`RWKV6`'s): the own weight's
gradient in the write gate's place."""

LIGHTNING_LEAVES = ("out", "final", "dq", "dk", "dv", "dg", "dh0")
"""Lightning attention's leaves (`_lightning_sites`): its draws gate no write, so no write gate's gradient."""

RWKV6 = recurrence.Hooks(decay='vector', delta=False, reads='before', own_weight=True, scale=128 ** -0.5)
"""RWKV6's recurrence as fla-core's `chunk_rwkv6` computes it: `o_t = scale q_t^T (S_{t-1} + (u k_t)
v_t^T)`, `S_t = exp(w_t) S_{t-1} + k_t v_t^T` (fla/ops/rwkv6/recurrent_naive.py), its scale fla's default
of keys 128 wide."""


class Site(NamedTuple):
    hooks: recurrence.Hooks
    draw: Callable[[int], tuple[Chunk, tuple[jax.Array, jax.Array]]]
    """A seed's operands (their documents' starts in place) and the cotangents of the output and final
    memory."""
    leaves: tuple[str, ...] = LEAVES
    """The leaves its tests read, which the recorder records: a forward's site its output and final memory
    alone, no gradient run."""
    paired: bool = False
    """Whether its recording sizes its seed count paired with Dew's own arm (`record_case`'s
    `dew`), as check 1's verdict pairs them: a site whose errors are heavy-tailed across draws alike in both
    arms, where fla compared with itself on other draws resolved no count within 512 seeds (the final
    memory under decays near zero)."""

    def arrays(self, seed: int) -> dict[str, np.ndarray | jax.Array]:
        """The seed's draw as host arrays, the recording's inputs (keeping tracers during `eval_shape`)."""
        operands, (out, final) = self.draw(seed)
        named = {"q": operands.query, "k": operands.key, "v": operands.value, "g": operands.log_decay,
                 "beta": operands.beta, "own": operands.own, "h0": operands.state, "dy": out, "dfinal": final,
                 "starts": operands.starts}
        out_arrays: dict[str, np.ndarray | jax.Array] = {}
        for name, value in named.items():
            if value is None:
                continue
            try:
                out_arrays[name] = np.asarray(value)
            except jax.errors.TracerArrayConversionError:
                out_arrays[name] = value
        return out_arrays


def chunk_of(arrays: dict) -> tuple[Chunk, tuple]:
    """A site's arrays as the operands and cotangents they were drawn as (`Site.arrays`)."""
    starts = arrays.get("starts")
    return (Chunk(arrays["q"], arrays["k"], arrays["v"], log_decay=arrays["g"], beta=arrays.get("beta"),
                  own=arrays.get("own"), state=arrays["h0"],
                  starts=None if starts is None else jnp.asarray(starts)),
            (arrays["dy"], arrays["dfinal"]))


def ruled(rule: Callable[[Chunk], tuple], arrays: dict, leaves: tuple[str, ...] = LEAVES) -> dict:
    """`rule`'s leaves on a site's arrays (`LEAVES`, those of `leaves`): its output and final memory, and
    where asked, each operand's gradient under the drawn cotangents, its documents' starts held fixed."""
    operands, cotangents = chunk_of(arrays)
    starts = operands.starts

    def run(given: Chunk):
        return rule(dataclasses.replace(given, starts=starts))

    given = dataclasses.replace(operands, starts=None)
    if not set(leaves) - {"out", "final"}:
        out, final = run(given)
        found = {"out": out, "final": final}
    else:
        (out, final), pull = jax.vjp(run, given)
        (grads,) = pull((cotangents[0].astype(out.dtype), cotangents[1].astype(final.dtype)))
        found = {"out": out, "final": final, "dq": grads.query, "dk": grads.key, "dv": grads.value,
                 "dg": grads.log_decay, "dbeta": grads.beta, "down": grads.own, "dh0": grads.state}
    return {name: found[name] for name in leaves}


def _with_cotangents(draw: Callable[[int], Chunk]) -> Callable[[int], tuple[Chunk, tuple]]:
    """A draw of operands with cotangents of their output, in its dtype, and their final memory, fp32,
    from the seed's own stream (`test_recurrence_chunk.cotangents`)."""
    from test_recurrence_chunk import cotangents

    def drawn(seed: int):
        operands = draw(seed)
        return operands, cotangents(operands, seed)

    return drawn


LIGHTNING = recurrence.Hooks(decay='scalar', delta=False)
"""Lightning attention's form (`recurrence_chunk.simple_gla`): a decay a head, no delta rule, no write
gate."""


def _lightning_sites() -> dict[str, Site]:
    """Lightning attention's site: its draws' queries, keys and values bf16, as MiniMax's layer calls the
    rule (test_recurrence_chunk's draws of one sequence)."""
    import test_recurrence_chunk as chunked

    def drawn(seed: int) -> Chunk:
        (operands,) = chunked.draw(LIGHTNING, packed=False, seed=seed)
        return dataclasses.replace(operands, **{name: getattr(operands, name).astype(jnp.bfloat16)
                                                for name in ("query", "key", "value")})

    return {"lightning": Site(LIGHTNING, _with_cotangents(drawn), LIGHTNING_LEAVES)}


def _rwkv6_sites() -> dict[str, Site]:
    """RWKV6's sites (`RWKV6`): test_recurrence_chunk's draws of one sequence and of packed documents, in bf16
    and fp32, each with its own weight, which the draw gives under `Hooks.own_weight`."""
    import test_recurrence_chunk as chunked

    sites = {}
    for label, dtype in (("bf16", jnp.bfloat16), ("fp32", jnp.float32)):
        for layout, packed in (("one sequence", False), ("packed", True)):
            def draw(seed, dtype=dtype, packed=packed):
                # Values 16 wide: fla-core's rwkv6 backward takes a value block of at least 16 (its dA
                # kernel's `tl.dot(do, v)`, K >= 16).
                (operands,) = chunked.draw(RWKV6, packed, seed, value_width=16)
                return dataclasses.replace(operands, **{name: getattr(operands, name).astype(dtype)
                                                        for name in ("query", "key", "value")})

            sites[f"rwkv6/{label}/{layout}"] = Site(RWKV6, _with_cotangents(draw), OWN_LEAVES)
    return sites


@functools.cache
def sites() -> dict[str, Site]:
    """Every recorded site by name."""
    return {**_rwkv6_sites(), **_lightning_sites()}
