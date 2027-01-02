"""DeepSeek-V4.1-Flash's tiny held to the release's own recorded runs (tests/reference_error.py).

recording.npz (tools/deepseek_v41_reference.py --record, pinned in the fetched store) holds the release's
outputs over drawn rows whose every selection clears the gate's margin, summarized over seeds with their
float64 truth, for check 1: the plain forward's logits and a cached walk's, the quantization-aware
forward's, and the cached run with DSpark's drafts. Dew's quantization-aware runs are held against the
float64 run that rounds where each rounded, every quantizer's input a leaf of its own
(docs/design/testing.md, a quantized computation's truth): a value within float32 noise of where a rounding
changes goes either way in two float32 runs, and in a float32 run and its float64 twin, so no truth that
rounds for itself holds every arm. step_truths.npz and quantized_step_truths.npz (--record-step-truths)
hold the training step's float64 truth alone at a few draws, which Dew's float64 step is held to leaf by
leaf: the step's float32 errors no count of draws resolves (testing.md, the training step's finding)."""


import deepseek_v41_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import float64_held
from deepseek_recorded import (
    assert_cached_run_as_recorded,
    assert_selections_clear,
    cleared_rows,
    held_to_the_release,
)
from deepseek_v41_support import TINY
from model_support import attending
from reference_error import as_given, assert_as_exact

source = pytest.fixture(scope="module")(deepseek_v41_support.source)


RECORDING = TINY / "recording.npz"
"""The release's plain logits over drawn rows whose every selection clears `selection_margins.MARGIN`,
every position's and a cached walk's past its prompt, summarized over seeds, beside the rows each seed drew
(recording_rows.npz; tools/deepseek_v41_reference.py --record)."""


VISION_RECORDING = TINY / "vision_recording.npz"
"""The vision half's recording (tools/deepseek_v41_reference.py --record-vision): the release's span, prefill
and teacher-forced steps over drawn image prompts its selections clear, summarized over seeds, the prompts
in vision_rows.npz."""


@pytest.fixture(scope="module")
@attending("reference")
def vision_source(tmp_path_factory):
    """The tiny with its vision half, loaded as the release ships the bundle (`vision_bundle`), and the
    recording's image prompts, each of whose selections, the release's cleared when it was recorded,
    Dew's plain forward over the whole prompt clears `selection_margins.MARGIN` by too, its prefill's and
    every step's among them (`assert_selections_clear`)."""
    from dew.interop import Pretrained
    from tools.deepseek_v41_numerics import unquantized, vision_bundle

    loaded = Pretrained.load(vision_bundle(tmp_path_factory.mktemp("bundle")), dtype="float32")
    plain = loaded.model.clone(language_model=unquantized(loaded.model.language_model))
    with np.load(TINY / "vision.npz") as fixture:
        # The site's shape, alike for every prompt (tools/deepseek_v41_reference.py `vision_layout`).
        shape = {"token_types": fixture["token_types"], "decode_prompt": fixture["decode_prompt"]}
    with np.load(TINY / "vision_rows.npz") as stored:
        prompts = [{name: stored[name][index] for name in stored.files}
                   for index in range(len(stored["input_ids"]))]
    media = shape["token_types"] >= 0
    indices = jnp.asarray(np.where(media, np.cumsum(media, -1) - 1, -1))
    calls = (((jnp.asarray(prompt["input_ids"]),),
              {"image_indices": indices,
               "conditioning": {"pixel_values": jnp.asarray(prompt["pixels"])[None, None]}})
             for prompt in prompts)
    assert_selections_clear(plain, loaded.variables, loaded.model_config, calls, "image prompt")
    return loaded, prompts, shape


@attending("reference")
# The recording's 32 seeds in map tasks: the cell took 147 s in train 1228's CI and 120.3 s cold in main
# 2f6b65a64's durations record, past one group's 120 s (row 12314).
@pytest.mark.check1_shards(seeds=32, per_task=16)
def test_an_image_prompt_is_on_par_with_the_releases(vision_source):
    """The vision half over drawn image prompts its selections clear: the span the image fills, the
    prefill's logits with it and each teacher-forced text step's after it, through Dew's cache
    (`vision_run`), on par with the release's from its float64 run's (check 1, the recording's), Dew's
    own float64 run of the bundle its truth (row 354): the span, and one full pass over the prompt and
    its steps, a float64 truth's products rounding alike at every shape (`model_support.called_outputs`,
    ledger 1543), where its prefill and steps compiled three programs more (row 7389)."""
    from model_support import float64_twin, recorded_site

    from tools.deepseek_v41_numerics import unquantized, vision_run

    loaded, prompts, shape = vision_source
    wide = float64_twin(loaded.model)
    # The quantizers off, as the reference ran (`vision_run`).
    plain = wide.clone(language_model=unquantized(wide.language_model))
    # The span and the full pass in one program (row 12314: the span compiled apart took 16 s of the test).
    whole = jax.jit(lambda variables, ids, indices, media: plain.apply(
        variables, ids, indices, media, method=lambda module, ids, indices, media: (
            module.conditioner(media), module(ids, image_indices=indices, conditioning=media))))
    prompt = int(shape["decode_prompt"])
    images = shape["token_types"] >= 0
    indices = jnp.asarray(np.where(images, np.cumsum(images, -1) - 1, -1))

    def leaves(model, variables, prompt) -> dict:
        span, prompt_logits, steps = vision_run(model, variables, {**prompt, **shape})
        return {"vision_span": span, "vision_prompt_logits": prompt_logits, "vision_decode_logits": steps}

    def twin(inputs):
        with jax.enable_x64(new_val=True):
            variables = float64_held(loaded.variables)
            media = {"pixel_values": jnp.asarray(inputs["pixels"], jnp.float64)[None, None]}
            span, logits = whole(variables, jnp.asarray(inputs["input_ids"]), indices, media)
            return {"vision_span": span[0], "vision_prompt_logits": logits[:, :prompt],
                    "vision_decode_logits": logits[:, prompt:]}

    site = "deepseek v41 vision"
    draw, recorded, truth, seeds = recorded_site(VISION_RECORDING, site, lambda seed: prompts[int(seed)],
                                                 twin)
    # Dew's run compiled as its users compile it, one program a draw's shape.
    assert_as_exact(lambda index, inputs: leaves(loaded.model, loaded.variables, inputs), recorded, draw,
                    site, seeds=seeds, truth_fn=truth)


# The recording's declared 32 seeds, a stage's 32 draws a map task: a draw takes about 4.5 s in the two arms
# (2026-11-13, cached-cost1) beside a task's 85 s of setup, so a task of 32 draws runs within the plan's site
# targets (v41-fit2: 226 to 233 s) where 8 a task spent half its seconds on setup (v41-fit1).
@attending("reference")
@pytest.mark.check1_shards(seeds=32, per_task=32)
def test_a_cached_run_and_its_drafts_are_on_par_with_the_releases(source):
    """The release's driver through Dew's cache (`cached_leaves`): the prefill of the prompt, each
    teacher-forced step's logits after it and DSpark's draft after each, fed the step's argmax, its logits
    and confidence, over drawn rows whose every selection and fed argmax clears (`cleared_cached_run`), on
    par with the release's from its float64 run's (check 1, the recording's)."""
    loaded, plain, reference = source
    with np.load(TINY / "recording_rows.npz") as stored:
        rows = stored["cached_rows"]
    assert_cached_run_as_recorded(RECORDING, loaded, plain, rows, int(reference["decode_prompt"]),
                                  "deepseek v41 plain cached")


@pytest.fixture(scope="module")
@attending("reference")
def recorded_rows(source):
    """The rows the recording drew (recording_rows.npz), each of whose selections Dew's plain forward clears
    `selection_margins.MARGIN` by too (`cleared_rows`)."""
    loaded, plain, _ = source
    with np.load(TINY / "recording_rows.npz") as stored:
        return cleared_rows(plain, loaded.variables, loaded.model_config, stored["rows"], "recorded row")


SHIFT = 8
"""How far the shifted rows' given positions sit past their indices: a multiple of every compression
rate, so a query that read entries by its given place would see SHIFT // rate windows of later tokens."""


@attending("reference")
@pytest.mark.shared_setup("recorded_rows")
def test_an_interior_gap_leaves_every_window_on_its_rows_real_tokens(source, recorded_rows):
    """Uncached, three padding slots inside each row leave each real token's sliding window counting
    its row's real tokens (`counted_places`), as a cache's slots count them, and its compressed windows
    and n-grams on them: over drawn rows the release selects over as it would without the gap, the real
    tokens' logits are on par with the release's of the rows without it from its float64 run's (check 1,
    the recording's), where a window counted by index let the gap crowd out the keys before it (audit
    NN-02)."""
    loaded, plain, _ = source
    at, gap = 5, 3
    draw, reference, truth, seeds = held_to_the_release(RECORDING, plain, loaded.variables, recorded_rows,
                                                         "deepseek v41 plain rows")

    @jax.jit
    def gapped(ids):
        filler = jnp.zeros((ids.shape[0], gap), ids.dtype)
        tokens = jnp.concatenate([ids[:, :at], filler, ids[:, at:]], axis=1)
        slots = jnp.arange(tokens.shape[1])
        real = (slots < at) | (slots >= at + gap)
        logits = plain.apply(loaded.variables, tokens, attention_mask=jnp.broadcast_to(real, tokens.shape))
        return jnp.concatenate([logits[:, :at], logits[:, at + gap:]], axis=1)

    assert_as_exact(as_given(lambda index, inputs: {"logits": gapped(jnp.asarray(inputs["input_ids"]))}),
                    reference, draw, "an interior gap", seeds=seeds, truth_fn=truth)


@attending("reference")
@pytest.mark.shared_setup("recorded_rows")
def test_shifted_positions_compute_the_unshifted_rows_logits(source, recorded_rows):
    """Uncached, positions given SHIFT past the tokens' indices: every rotation is relative, each
    compressed entry is visible by its window's tokens' ranks and rotates at its window's first given
    place, where its queries rotate (`window_origins`), so over drawn rows the logits are on par with
    the release's of the rows at their indices from its float64 run's (check 1, the recording's);
    entries visible by the given places showed each query windows of later tokens, and entries rotated
    at zero-based origins sat SHIFT away from their queries (audit NN-03)."""
    loaded, plain, _ = source
    draw, reference, truth, seeds = held_to_the_release(RECORDING, plain, loaded.variables, recorded_rows,
                                                         "deepseek v41 plain rows")

    @jax.jit
    def shifted(ids):
        return plain.apply(loaded.variables, ids,
                           positions=jnp.broadcast_to(jnp.arange(ids.shape[1]) + SHIFT, ids.shape))

    assert_as_exact(as_given(lambda index, inputs: {"logits": shifted(jnp.asarray(inputs["input_ids"]))}),
                    reference, draw, "shifted positions", seeds=seeds, truth_fn=truth)
