"""Mamba-2 against transformers' recorded (tools/mamba2_reference.py, `write_seeded`): its scan
(`mamba2_chunk_scan`, `mamba2_selective_state_update`), one `Mamba2Mixer` layer and a seeded
`Mamba2ForCausalLM` (modeling_mamba2.py) on seeded draws at each site (`ssd_support`'s), in fp32 (bf16 for
the layer too) with their float64 truth. Each of Dew's forms (chunked or recurrent, a cut sequence, chunk
sizes, decoding, padding, packing, forward mode, the model's padded rows and decode) is held to the site's
recording (check 1, `assert_recorded_as_exact`), and a computation that leaves out what a site checks moves
past its rounding (`assert_recorded_moves`). Nothing here imports torch.
"""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from forks_support import LAYOUTS, assert_forks_as_own_rows
from model_support import attending, decode_through
from reference_error import (
    assert_as_exact,
    declared_seeds,
    indexed_recording,
    recorded_weighing,
    recording,
    with_gradients,
)
from ssd_support import (
    FIXTURES,
    LAYER_SHAPES,
    PREFILL,
    mamba2_layer,
    mamba2_layer_draw,
    mamba2_layer_params,
    mamba2_site,
)

from dew.nn.mixers.mamba2 import chunk_ssd

SEEDED = FIXTURES / "ssd_seeded.npz"


@pytest.fixture(scope="module")
def reference():
    return dict(np.load(FIXTURES / "ssd.npz"))


@pytest.fixture(scope="module")
def seeded_reference():
    return recording(SEEDED)


def _recorded(reference, site):
    """The site's declared seeds, and its draw, recorded transformers arm and truth (`indexed_recording`):
    the truth Dew's float64 twin, which the recorder held to transformers' float64 at every seed."""
    seeds = declared_seeds(SEEDED)[site]
    inputs_of, twin = mamba2_site(site)
    return seeds, *indexed_recording(reference, site, seeds, inputs_of=inputs_of,
                                     truth_fn=jax.jit(lambda inputs: twin(site, inputs)))


def assert_recorded_as_exact(reference, site, run=None, label: str | None = None, weighed: bool = False):
    """Dew's `run(inputs)` (the site's own computation by default, Dew's float64 twin's in the inputs' dtype:
    `ssd_support.mamba2_site`) on par with transformers' recorded at the site (check 1); `weighed` where it
    stays undecided, at the recording's declared `<site>.conditioning` seeds, its rounding scale the one
    recorded beside transformers' outputs (`<site>.scale.*`, its own computation's)."""
    seeds, draw, recorded, truth = _recorded(reference, site)
    _, twin = mamba2_site(site)
    run = (lambda inputs: twin(site, inputs)) if run is None else run
    assert_as_exact(jax.jit(lambda index, inputs: run(inputs)), recorded, draw,
                    label or f"transformers {site}", seeds=seeds, truth_fn=truth,
                    **(recorded_weighing(reference, site) if weighed else {}))


@attending("reference")
def test_the_chunked_scan_matches_the_reference(seeded_reference):
    assert_recorded_as_exact(seeded_reference, "scan")


@attending("reference")
def test_a_carried_state_matches_the_reference(seeded_reference):
    assert_recorded_as_exact(seeded_reference, "carried")


def scan_operands(arrays):
    """A scan draw's operands as the module hands them to the scan: the step through softplus with its
    bias."""
    names = ("x", "dt", "A", "B", "C", "D", "dt_bias")
    x, dt, A, B, C, D, bias = (jnp.asarray(arrays[name]) for name in names)
    return x, jax.nn.softplus(dt + bias), A, B, C, D


@attending("reference")
@pytest.mark.parametrize("size", [7, 256])
def test_the_chunk_size_does_not_change_the_scan(seeded_reference, size):
    """The scan at chunks of 7 and of 256 tokens against transformers' scan at its own 32 ('scan')."""
    def chunked(arrays):
        output, final = chunk_ssd(*scan_operands(arrays), None, size)
        return {"output": output, "final": final}

    assert_recorded_as_exact(seeded_reference, "scan", chunked, f"a chunk of {size}")


@attending("reference")
def test_the_layer_matches_mamba2_mixer(seeded_reference):
    """The whole mixer on transformers' weights, fresh at each seed: the projection, the conv with its bias,
    the step, the scan with two heads per group, the D skip, the gated norm and the output projection, its
    weights loaded under Dew's names (check 1 against the recorded mixer)."""
    variables = mamba2_layer_params(mamba2_layer_draw(0))
    width = LAYER_SHAPES["hidden"][-1]
    template = nn.unbox(jax.eval_shape(mamba2_layer().init, jax.random.key(0), jnp.zeros((1, 4, width))))
    assert jax.tree.map(jnp.shape, variables) == jax.tree.map(jnp.shape, template)
    assert_recorded_as_exact(seeded_reference, "layer")


ON_A_TPU = pytest.mark.tpu(reason="the layer as a TPU runs it, its scan the Pallas kernel (row 678)")


@attending("reference")
@pytest.mark.parametrize("site", [pytest.param("layer", marks=ON_A_TPU, id="layer-tpu"),
                                  pytest.param("layer_bf16", marks=ON_A_TPU, id="layer_bf16-tpu")])
def test_the_layer_on_a_tpu_matches_mamba2_mixer(seeded_reference, site):
    """The mixer's forward on a TPU, its scan the route's (`recurrence_chunk.SCAN`: the Pallas kernel,
    `ssd._chunk_scan`), against transformers' recorded mixer, the truth the float64 twin on the host (check
    1): the step a TPU runs, not its lowering's printed calls (row 678)."""
    assert_recorded_as_exact(seeded_reference, site)


@ON_A_TPU
def test_the_layers_gradient_on_a_tpu_is_as_exact_as_its_portable_math():
    """The mixer's output and the gradients of its every weight and its hidden states on a TPU, its scan the
    route's Pallas kernel, against the same mixer with its scan the portable math (`generation.chosen`) on the
    TPU, the truth the float64 mixer on the host (check 1): the backward a TPU runs (row 678)."""
    from dew.nn.kernels import generation

    def draw(seed):
        arrays = mamba2_layer_draw(seed)
        cotangent = np.random.default_rng(np.random.SeedSequence([seed, 3])).standard_normal(
            LAYER_SHAPES["hidden"]).astype(np.float32)
        return mamba2_layer_params(arrays), jnp.asarray(arrays["hidden"]), jnp.asarray(cotangent)

    def run(variables, hidden):
        return mamba2_layer(hidden.dtype).apply(variables, hidden)

    def portable(variables, hidden):
        with generation.chosen(ssd="xla"):
            return run(variables, hidden)

    assert_as_exact(jax.jit(with_gradients(run)), jax.jit(with_gradients(portable)), draw,
                    "the Mamba-2 mixer's gradient on a TPU", seeds=64,
                    truth_fn=jax.jit(with_gradients(portable)))


@attending("reference")
@pytest.mark.check1_shards(seeds=64, per_task=32)
def test_the_layer_decodes_as_it_prefills(seeded_reference):
    """A prefill against the cache and single-token steps after it, against transformers' mixer at each step's
    width ('decoded'): the conv tail and the SSM state both cross the step boundary. Its 64 recorded seeds,
    a decode's prefill and steps compiled at each seed's widths, took 115 s of 143 cold on armada's CI CPU:
    CI draws them in map tasks of 32 (ledger 3821)."""
    module = mamba2_layer()
    variables = mamba2_layer_params(mamba2_layer_draw(0))
    hidden = jnp.asarray(mamba2_layer_draw(0)["hidden"])
    _, cache, _ = decode_through(module, variables, hidden, prefill=PREFILL)
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(cache))

    def decoded(arrays):
        return {"output": decode_through(module, mamba2_layer_params(arrays), jnp.asarray(arrays["hidden"]),
                                         prefill=PREFILL)[0]}

    assert_recorded_as_exact(seeded_reference, "decoded", decoded, "decoded")


@attending("reference")
def test_the_layer_takes_forward_mode(seeded_reference):
    """`jax.jvp` through the layer, as MeanFlow and consistency training trace a model: its tangent along a
    drawn direction against transformers' (`torch.func.jvp`, 'tangent'). The D skip's custom VJP refused
    forward mode on every target (row 1933), so a hybrid with Mamba-2 layers trained on neither. Its SSD
    scan's output cancels on some tokens, so every arm's rounding is amplified unevenly and the unweighted
    pool stays heavy-tailed at any count: undecided there, the site is judged weighed, its scale
    transformers' own computation's, recorded beside its outputs (row 5287)."""
    assert_recorded_as_exact(seeded_reference, "tangent", label="the layer's tangent", weighed=True)


FORKED_GRADIENT_SEEDS = {"permuted": 64, "one token each": 256, "tree": 128}
"""Check 1's declared seeds for the Mamba-2 layer's gradients over forks by layout (`forks_support`), sized by
`seeds_for` on armada."""


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_documents_that_continue_another_read_its_state_and_history_as_their_own_rows_do(layout):
    """The Mamba-2 layer over forks (`dew.batch.Forks`) gives each document's tokens, and the gradients
    through them, what its own row of its ancestors and itself gives (check 1; `forks_support`), a document
    of one token through the chunked scan."""
    hidden = mamba2_layer_draw(0)["hidden"]
    assert_forks_as_own_rows(mamba2_layer(), mamba2_layer_params(mamba2_layer_draw(0)), hidden.shape[-1],
                             layout, "Mamba-2", gradient_seeds=FORKED_GRADIENT_SEEDS[layout])


