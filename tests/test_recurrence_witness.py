"""The recurrence step witness (tests/recurrence_witness.py) on the forms and geometries its native cells
take (tests/test_native_certificates.py: two value heads on a key head, on mma.sync's bundle and warpgroup
MMA's), interpreted: each record the launches keep inside its step's enclosure (rows 5412, 5421)."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest
import recurrence_witness as rw
from interval_certificates import point, staged

from dew.nn.kernels import generation
from dew.nn.kernels.templates import product

TARGETS = ("sm80", "sm90")
"""The native cells' bundles: mma.sync's (an A100's) and warpgroup MMA's (an H100's)."""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("delta", [True, False], ids=["delta", "keys gated"])
def test_a_grouped_backwards_records_lie_in_their_key_heads_enclosures(target, delta):
    """Two value heads on a key head: the fast backward's queries' and keys' gradients, and the scores'
    without the delta rule, are the key head's (each value head's summed in fp32 where it leaves,
    `mainloop_backward._query_key`), and so under it the keys launch's finished keys' gradient, its value
    heads' summed and the queries and keys launch's added (`mainloop_backward._keys_back`); each record
    inside the sum of its value heads' enclosures, every other a value head's own (`rw.back_witnessed`)."""
    with generation.assumed(target, interpreted=True):
        back = rw.recorded_backward(rw.draw(0, "mild", heads=2), delta=delta)
        held = rw.back_witnessed(back, rw.interpreted_lane())
    for name, inside in held.items():
        assert np.all(inside), (name, float(np.mean(inside)))


def test_a_key_decays_forward_on_an_a100s_bundle_is_witnessed_its_read_out_past_its_walk():
    """Kimi delta attention's bf16 forward on mma.sync's bundle (an A100's), whose walks scope their rings
    apart, the intra walk's read-out tiles in a scope of their own past its walk (`intra._read_out_staged`,
    row 13507): every record inside its step's enclosure (`rw.assert_key_decays_witnessed`)."""
    with generation.assumed("sm80", interpreted=True):
        rw.assert_key_decays_witnessed(rw.interpreted_lane(), heads=2)


def test_two_bf16_parts_of_a_value_sum_within_its_staged_reach():
    """fp32 values split into two bf16 parts (`product.formed`, a 16-bit call's doubling merges' operands in
    fp32, `mainloop.merge_parts`) sum within the witness's reach of the value
    (`interval_certificates.staged`), subnormals among them, whose second part rounds below bf16's normals at
    an absolute step, or flushes on a lane that flushes (this CPU's): a value near 1e-40 dropped 2^-134
    where the reach held none, and Kimi's steep inverse lay one bf16 step outside its enclosure on a GH200
    (row 10007)."""
    rng = np.random.default_rng(0)
    x = np.concatenate([np.float32([1.0e-40, -6.43e-40, 1.956e-38, 2.5e-38, -1.4e-45, 0.0, 1.0, -3.7e-3]),
                        rng.standard_normal(256).astype(np.float32) * np.float32(2.0) ** rng.integers(
                            -149, 20, 256).astype(np.float32)])
    total = sum(np.asarray(part, np.float64) for part in product.formed(jnp.asarray(x), 2))
    found = staged(point(x), dataclasses.replace(rw.interpreted_lane(), held=2, wide=True))
    assert np.all((found.lo <= total) & (total <= found.hi)), x[(total < found.lo) | (total > found.hi)]


