"""Selective scan gradients, step formation and forked Mamba continuations."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import pytest
from forks_support import assert_forks_as_own_rows
from reference_error import FEWEST_SEEDS, assert_as_exact
from selective_support import RATES_PAST_THE_RANGE, rate_past_the_range, stepwise

from dew.nn.mixers.mamba import Mamba, selective_scan


def channelled(fn, leaf):
    """`fn(x, dt, A, B, C, D, state)` as `run(x, dt, A, B, C, D, state, cotangent)`, which returns the
    gradient of `B` or of `C` (`leaf`) under the cotangent alone: each a sum over the channels of its own
    transpose, measured apart (row 8563)."""
    def run(x, dt, A, B, C, D, state, cotangent):
        moving = {"B": B, "C": C}

        def scanned(value):
            given = {**moving, leaf: value}
            return fn(x, dt, A, given["B"], given["C"], D, state)

        _, pull = jax.vjp(scanned, moving[leaf])
        return pull(cotangent)[0]

    return run


@pytest.mark.parametrize('leaf', ['B', 'C'])
@pytest.mark.parametrize('case', RATES_PAST_THE_RANGE)
def test_a_scans_b_and_c_gradients_sum_their_channels_as_the_recurrence(case, leaf):
    """The gradient of B and of C, each apart (`channelled`), of the chunked scan at a rate past float32's
    range (`rate_past_the_range`, 128 channels): on par from float64 with the recurrence a token at a time
    (`stepwise`, check 1), their channel sums paired as its autodiff's. C's: where the readout's transpose
    summed 128 channels in a dot, red here (row 8563). B's: a parity guard on the write's spread, which
    XLA:CPU's reduce of a broadcast's transpose held before too."""
    def scan(x, dt, A, B, C, D, state):
        return selective_scan(x, dt, A, B, C, D, state=state, chunk_size=16)

    exact = jax.jit(channelled(stepwise, leaf))
    assert_as_exact(jax.jit(channelled(scan, leaf)), exact, functools.partial(rate_past_the_range, case),
                    f"the chunked scan's {leaf} gradient at a rate past float32's range, {case}",
                    seeds=FEWEST_SEEDS, truth_fn=exact)


# Each layout once, each kernel at least once.
@pytest.mark.parametrize("layout, kernel", [("permuted", "rime"), ("tree", "xla"),
                                            ("one token each", "rime")],
                         ids=["permuted-rime", "tree-xla", "one token each-rime"])
def test_documents_that_continue_another_read_its_state_and_history_as_their_own_rows_do(layout, kernel):
    """The Mamba layer over forks (`dew.layout.Forks`) gives each document's tokens, and the gradients through
    them, what its own row of its ancestors and itself gives (check 1; `forks_support`): its selective scan
    enters each document's own state (`recurrence_selective.selective_scan`'s `entered`), on the portable math
    and on Rime's walk (`kernel`; its forked walk, one span a row through its forks table, planned for an sm90
    and lowered to its composites' meaning off a GPU, `rime_routes`, where the layer's products stay the
    host's: its kernels' gradients summed in Dew's blocks, not in those XLA:CPU's library sizes by the host's
    L1 data cache, which under a GPU assumed for the whole call parted the arms on a 48 KB host, `out_proj`
    1.73 times its own rows' error). Over 32 rows, where JAX's own fp32 sum of its skip's
    gradient parted the arms (`D` 1.63 to 1.78 times its own rows' error), which Dew's one broadcast sums
    alike (`precision.broadcast_summed`, row 14320); at widths whose step projection's gradient check 1
    resolves at its declared seeds under the gate's switch (its kernel `[2, 16]` sized 128 to over 512 seeds
    there, `[8, 32]` 32)."""
    from generation_support import interprets, rime_routes

    mixer = Mamba(emb_features=16, intermediate_size=32, state_size=4, time_step_rank=8, chunk_size=4)
    variables = jax.jit(mixer.init)(jax.random.key(0), jnp.ones((1, 4, 16), jnp.float32))
    with rime_routes("sm90") if kernel == "rime" and interprets() else contextlib.nullcontext():
        assert_forks_as_own_rows(mixer, variables, 16, layout, "Mamba", rows=32, gradient_seeds=64,
                                 selective_scan=kernel)
