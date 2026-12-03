"""Kimi K3's text decoder against the released remote code.

kimi-k3-source holds the released config and the name, dtype and shape of
every tensor of moonshotai/Kimi-K3 at f831ab6 (read off the 96 shard
headers). kimi-k3-tiny is written by tools/kimi_k3_reference.py from the
pinned modeling_kimi_linear.py with fla-core 0.5.2's kernels in fp32 on
CUDA; its routed experts are compressed-tensors MXFP4 as in the release.
Its numerics.npz is the same released model evaluated in float64 on the
CPU, fla's kernels answered by its own torch references
(tools/kimi_k3_reference.py truth), which Dew and the reference are both
measured from (tests/reference_error.py). No model weights are downloaded
at test time.
"""

from pathlib import Path

import numpy as np
import pytest
from kimi_support import RECORDING, assert_update_as_exact, drawn_batch, exported, kimi_source, recorded_dew
from model_support import attending
from recorded_runs import assert_as_exact_as_recorded

from dew.interop.codecs import decode_e2m1, quantize_packed_mxfp4

ROOT = Path(__file__).parent / "fixtures" / "hf"
TINY = ROOT / "kimi-k3-tiny"


@pytest.fixture(scope="module")
@attending("reference")
def source():
    return kimi_source(TINY)


FIXTURE = TINY / RECORDING
OUTPUTS = ("logits", "stepped")
"""The leaves `dew` gives, the site's recorded leaves (tools/venv_reference.py's `kimi-k3`)."""
SEEDS = 32
"""The declared seeds, sized by `seeds_for` paired as the recording confirmed them."""
draw = drawn_batch
dew = recorded_dew(TINY, OUTPUTS)


@attending("reference")
def test_forward_and_cached_decode_match_the_reference_over_left_padding():
    """fp32 logits over drawn batches of 70 tokens (past one KDA chunk), one row left-padded by 9, and the
    first row's cached decode (40 tokens prefilled, then one a step), on par with fla 0.5.2's on CUDA with
    its intra-chunk solve in IEEE fp32, the decode against the release's forwards at the shapes each step
    computes (ledger 1543), over the recorded seeds (check 1, tools/venv_reference.py kimi-k3), Dew's
    float64 forward the truth."""
    assert_as_exact_as_recorded(FIXTURE, "kimi-k3", SEEDS, draw, dew,
                                "Kimi K3's logits and cached decode")


@attending("reference")
def test_one_sgd_step_updates_the_logits_as_exactly_as_the_reference(source):
    """One all-parameter SGD step at the reference's learning rate (1e-2,
    which moves the logits by up to 4.2). The loss is within 1e-5 of the
    reference's (9.5e-7 apart). One run's distance of the updated logits
    from a float64 step is a draw of a few degrees of freedom (Dew's draws
    here run from 0.54 to 1.98 times the reference's first), so they are
    held over the fixture's 52 residual orders, each moving MXFP4's groups
    of 32 whole (orders.npz, tests/residual_orders.py), by
    `assert_as_exact_over_orders`. Dew's RMS over them is 0.75 of the
    reference's on CPU, 0.71 on an AVX-512 CPU (Intel SDE's Ice Lake server)
    and 0.69 on an RTX 4080."""
    assert_update_as_exact(source, TINY)


@attending("reference")
def test_update_exports_the_trained_model_back_in_the_source_layout(source, tmp_path):
    """The model stepped once (`sgd_step`, whose numerics the test above holds,
    apart so each fits its group, ledger 4330) and exported: the export writes
    every source name back: towers byte-exact, A_log zero-padded to its stored
    length, trained experts as MXFP4 pairs, everything else as trained;
    reloading reproduces that."""
    trained, restored, written, shipped = exported(source, TINY, tmp_path)
    assert set(written) == set(shipped)
    for name in shipped:
        if name.startswith(("vision_tower.", "mm_projector.")):
            np.testing.assert_array_equal(written[name], shipped[name])
        if name.endswith("A_log"):
            assert written[name].shape == shipped[name].shape and not written[name][2:].any()
    assert (
        written["language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed"].dtype == np.uint8
    )
    for name, after in restored.items():
        before = np.asarray(trained[name])
        if ".experts." in name:
            # Stacked [E, in, out]; compressed-tensors groups each [out, in] weight along its input.
            before = decode_e2m1(*quantize_packed_mxfp4(before.swapaxes(-1, -2))).swapaxes(-1, -2)
        np.testing.assert_array_equal(np.asarray(after), before, err_msg=name)


