"""Train, save and reload tiny decoder releases through their source layouts.

The export must preserve every bound or retained tensor and load in the declared reference.
Transformers ignores some prediction layers. The depth tests check those through their
own released composition or Dew's reload. tools/decoder_export_reference.py reproduces
the measurements, including gradients in each checkpoint's storage order.
"""


import dataclasses
import json
from pathlib import Path

import jax
import numpy as np
import pytest
from interop_support import assert_restores, clearing_selections, reference_read, token_draw
from model_support import attending, cached_round_trips
from reference_error import (
    FACTOR,
    ORDERS,
    as_given,
    assert_as_exact,
    assert_as_exact_over_orders,
    assert_computes_the_oracle,
    distance,
    within,
)
from residual_orders import model_axes, orders, permuted, residual_width

from dew.interop import Pretrained
from dew.interop.safetensors_io import save_hf_layout
from dew.interop.sources import load_shards
from tools import decoder_export_reference as tool

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "hf"


CASES = {case.name: case for case in tool.CASES}
EXPORTED = ("mixtral", "glm_moe_dsa", "deepseek_v3", "deepseek_v4", "kimi_k25", "qwen3_next", "glm5_next",
            "llama4_text", "gpt_neox", "mamba2", "opt")
"""The families each round-trip claim is held on, one of each layout an export writes back: per-expert
tensors (Mixtral's), latent attention with routed experts (DeepSeek V3's), sparse attention (GLM DSA's),
compressed attention (DeepSeek V4's), Kimi's, a gated delta net hybrid (Qwen3-Next's), GLM-5's prediction
depths, fused experts (Llama 4's), a dense decoder of each attention layout (GPT-NeoX's, OPT's) and a state
space model (Mamba 2's)."""
BALANCED = ("deepseek_v3", "deepseek_v4", "kimi_k25", "glm5_next")
"""The balanced families the bias's movement is held on: every balanced family went red at once (one event),
so one of each router a balance moves (DeepSeek V3's, V4's, Kimi's, GLM-5's)."""
# The families whose training claim is held to the reference's gradients
# too: dew's gradient of the next-token cross entropy, written back into
# the source's tensor layout, against the reference's `.grad`.
GRADIENTS = ("glm_moe_dsa", "deepseek_v4", "kimi_k25", "qwen3_next", "glm5_next")
EXPORT_SEEDS = {"mixtral": 8, "qwen3_moe": 8, "glm4_moe": 8, "glm_moe_dsa": 32, "deepseek_v2": 8,
                "deepseek_v3": 8, "deepseek_v32": 8, "deepseek_v4": 32, "kimi_k2": 8, "kimi_k25": 8,
                "llama4_text": 8, "olmo3": 8, "opt": 8, "gpt_neox": 8, "mamba2": 8, "glm5_next": 16}
"""Each family's check-1 seeds over its trained export's logits (`export_logits_site`), the fewest whose
verdict resolves, paired with Dew's arm (`reference_error.seeds_for`, armada's CPU, 2026-11-20)."""


def export_draw(trip, label: str, method=None):
    """Check 1's draw of ids for a trained export: in the fixture's own range (`token_draw`: 23 to 246, clear
    of every family's special and media placeholder ids, whose rules the two implementations read apart),
    redrawn where a selection of its forward, or of its `method` (a prediction depth's over its trunk's,
    `predicted`), would break apart between the runs (`clearing_selections`: a mixture's routing, a lightning
    indexer's top-k)."""
    ids = np.asarray(trip.ids)
    drawn = token_draw(0xDE0, int(ids.max()) + 1, ids.shape, low=int(ids.min()))
    return clearing_selections(trip.reloaded, drawn, label, method=method)


def export_logits_site(trip, label: str):
    """Check 1's site of a trained export's logits (row 1305: it held one draw, the fixture's own ids): Dew's
    forward over the trained weights, and transformers' over the exported files (`interop_support
    .reference_read`), on drawn ids (`export_draw`); the truth transformers in float64 over the same files.
    Its arms, draw and truth, as `assert_as_exact` and `seeds_for` take them."""
    forward = jax.jit(trip.source.model.apply)
    return (as_given(lambda tokens: np.asarray(forward(trip.trained, tokens), np.float64)),
            reference_read(trip.case, trip.export, wide=False), export_draw(trip, label),
            reference_read(trip.case, trip.export, wide=True))


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    return tmp_path_factory.mktemp("decoder-export")


@pytest.fixture(scope="module")
def trips(workspace):
    """Share each family's trained export across all its checks."""
    return cached_round_trips(tool.round_trip, CASES, workspace)


@pytest.fixture(params=EXPORTED, ids=EXPORTED)
def trip(request, trips):
    return trips(request.param)


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
def test_every_source_tensor_is_bound_or_retained_and_written_back(trip):
    """Reload the actual trained leaves after checking the source inventory.
    GPT-NeoX regenerates its table instead of binding the original names."""
    bound = [layout.name for layout in trip.source.weight_layouts]
    retained = set(trip.source.retained_tensors)

    if trip.case.name != "gpt_neox":
        assert len(bound) == len(set(bound)), "a source tensor is bound twice"
        assert not retained & set(bound), "a tensor is both bound and retained"
        assert set(bound) | retained == set(trip.source_tensors)
    assert set(trip.exported_tensors) == set(trip.source_tensors)
    for name, tensor in trip.source_tensors.items():
        assert trip.exported_tensors[name].shape == tensor.shape, name
        if name in retained or name.endswith('.tid2eid'):
            np.testing.assert_array_equal(trip.exported_tensors[name], tensor, err_msg=name)
            assert trip.exported_tensors[name].dtype == tensor.dtype, name
    assert_restores(trip.source.model, trip.trained, trip.reloaded)


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
def test_transformers_reads_the_trained_export(trip, tmp_path):
    """The export is a checkpoint the reference implementation loads with a
    clean report (`tool.reference_model`), and Dew's trained logits are as
    exact as transformers' own over the exported files: tests/reference_error.py's
    rule, against transformers in float64 over the same files. A case with
    `orders` is held over ORDERS residual orders of the trained weights, each
    exported and read by transformers, after checking in float64 that an
    order computes the same logits."""
    directory = FIXTURES / trip.case.fixture
    assert json.loads((trip.export / "config.json").read_text()) == json.loads(
        (directory / "config.json").read_text())
    source_file = directory / "generation_config.json"
    exported_file = trip.export / "generation_config.json"
    expected = json.loads(source_file.read_text()) if source_file.exists() else {}
    actual = json.loads(exported_file.read_text()) if exported_file.exists() else {}
    assert actual == expected
    label = f"{trip.case.name} logits"
    if not trip.case.orders:
        ours, theirs, draw, truth = export_logits_site(trip, label)
        assert_as_exact(ours, theirs, draw, label, seeds=EXPORT_SEEDS[trip.case.name], truth_fn=truth)
        return
    forward = jax.jit(trip.source.model.apply)  # one compile for every order
    mine, theirs = [], [distance(trip.theirs, trip.truth)]
    axes = model_axes(trip.source.model)
    for k, order in enumerate(orders(residual_width(trip.trained, axes), ORDERS, tool.SEED)):
        variables, export = permuted(trip.trained, order, axes), tmp_path / str(k)
        mine.append(distance(np.asarray(forward(variables, trip.ids)), trip.truth))
        if k == 0:
            continue
        trip.source.save(export, variables=variables)
        theirs.append(distance(tool.reference_logits(trip.case, export, trip.ids), trip.truth))
        if k == 1:
            model = trip.source.model
            roundings = model.num_layers * (model.emb_features + trip.ids.shape[1]) + model.emb_features
            assert_computes_the_oracle(tool.reference_logits(trip.case, export, trip.ids, wide=True),
                                       trip.truth, f"{label} in order 1", roundings=roundings)
    assert_as_exact_over_orders(mine, theirs, label)


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", GRADIENTS, ids=GRADIENTS)
def test_the_gradients_match_the_reference_implementation(name, trips):
    """Compare all trunk next-token CE gradients by source tensor name.

    This gate does not claim prediction-loss gradient parity for the
    ordinary reference classes, which do not execute those depths; V4 is
    the exception, whose raw-stream depth runs under the actual
    LMObjective loss and whose depth gradients are therefore compared too.
    Selector gradients must be absent in the reference and exactly zero in
    Dew. The helper starts from every non-None upstream gradient and
    enforces the source/layout bijection before reporting errors.

    The gradients are held to the reference's in float64 by the float64
    rule: Dew's deviation from them, entry by entry relative to
    max(1, |truth|) and pooled over every compared tensor, within FACTOR of
    the reference's own. Pooled, one tensor's rounding draw does not decide
    it, and a wrong tensor still adds its whole error: Dew and the reference
    each sit about 6e-5 from float64 on qwen3_next's first conv taps on an
    H100, and 1.05e-4 apart, which a constant bound between the two read as
    a failure, Dew the nearer.
    """
    trip = trips(name)
    errors = tool.gradient_parity(trip)
    mine, theirs = (np.concatenate([pair[side] for pair in errors.values()]) for side in (0, 1))
    assert np.all(np.isfinite(mine)), sorted(tensor for tensor, (ours, _) in errors.items()
                                             if not np.all(np.isfinite(ours)))
    worst = max(errors, key=lambda tensor: float(np.max(np.abs(errors[tensor][0]))))
    assert within(distance(mine, 0), FACTOR * distance(theirs, 0)), (
        f"dew is {distance(mine, 0):.3e} from float64, the reference {distance(theirs, 0):.3e}; "
        f"dew's largest deviation is on {worst}")


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", BALANCED, ids=BALANCED)
def test_the_balancing_bias_moves_by_its_rate_and_lands_in_the_export(name, trips):
    """The routers' balancing bias is state the step moves, not a
    parameter. It is a sign step of the balance rate, taken in float32 and
    rounded once to the bias's dtype (`routing._updated_bias`), so every
    entry of the exported bias is, bit for bit, where the checkpoint left
    it or that one step away, and some expert's entry has moved."""
    trip = trips(name)
    rate = CASES[name].balance_rate
    assert rate is not None
    biases = [layout.name for layout in trip.source.weight_layouts
              if layout.paths[0][-1] == "e_score_correction_bias"]
    assert biases, f"{name} carries no balancing bias"

    for bias in biases:
        source, exported = trip.source_tensors[bias], trip.exported_tensors[bias]
        assert exported.dtype == source.dtype, bias
        wide = source.astype(np.float32)
        held = [source, *((wide + np.float32(sign) * np.float32(rate)).astype(source.dtype)
                          for sign in (-1, 1))]
        bits = np.dtype(f"u{source.dtype.itemsize}")
        stepped = [np.asarray(candidate).view(bits) == exported.view(bits) for candidate in held]
        assert np.all(np.logical_or.reduce(stepped)), f"{bias} moved by other than one whole rate step"
        assert not np.all(stepped[0]), f"{bias} did not move"


@attending("reference")
def test_a_quantized_source_exports_trained_weights_in_its_original_format(tmp_path):
    """The source config describes real FP8 bytes after a training update."""
    import torch
    from safetensors.torch import load_file, save_file

    directory = tmp_path / "fp8"
    source = FIXTURES / "deepseek-v3-tiny"
    tensors = load_shards(source)
    config = json.loads((source / "config.json").read_text())
    scaled = "model.layers.0.self_attn.o_proj.weight"
    rounded = torch.from_numpy(np.array(tensors[scaled], copy=True)).to(
        torch.float8_e4m3fn
    )
    dense_tensors = {**tensors, scaled: rounded.float().numpy()}
    expected_directory = tmp_path / "dequantized"
    save_hf_layout(dense_tensors, config, expected_directory)
    config["quantization_config"] = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
    }
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config))
    packed = {
        name: torch.from_numpy(np.array(value, copy=True))
        for name, value in tensors.items()
    }
    packed[scaled] = rounded
    packed[scaled + "_scale_inv"] = torch.ones((1, 1), dtype=torch.float32)
    save_file(packed, str(directory / "model.safetensors"))
    quantized = Pretrained.load(directory, dtype="float32")
    expected = Pretrained.load(
        expected_directory, dtype="float32"
    )
    ids = np.load(source / "input_ids.npy")
    np.testing.assert_array_equal(
        tool.logits(quantized, quantized.variables, ids),
        tool.logits(expected, expected.variables, ids),
    )
    state = tool.train(CASES["deepseek_v3"], quantized, ids)
    destination = tmp_path / "exported"
    quantized.save(destination, variables=state.variables)
    packed_export = load_file(str(destination / "model.safetensors"))
    assert packed_export[scaled].dtype == torch.float8_e4m3fn
    assert json.loads((destination / "config.json").read_text()) == config
    float_export = {
        name: value.float().numpy()
        for name, value in packed_export.items()
        if name != scaled + "_scale_inv"
    }
    float_export[scaled] = (
        packed_export[scaled].float() * packed_export[scaled + "_scale_inv"][0, 0]
    ).numpy()
    original_quantized = dense_tensors[scaled]
    assert not np.array_equal(float_export[scaled], original_quantized)
    plain_config = {name: value for name, value in config.items() if name != "quantization_config"}
    plain_directory = tmp_path / "decoded-export"
    save_hf_layout(float_export, plain_config, plain_directory)
    decoded = Pretrained.load(plain_directory, dtype="float32")
    reloaded = Pretrained.load(destination, dtype="float32")
    np.testing.assert_array_equal(tool.logits(reloaded, reloaded.variables, ids),
                                  tool.logits(decoded, decoded.variables, ids))
    for layout in quantized.weight_layouts:
        if layout.name != scaled:
            np.testing.assert_array_equal(float_export[layout.name], layout.export(state.variables))
    without_provenance = dataclasses.replace(quantized, quantized={})
    with pytest.raises(ValueError):
        without_provenance.save(tmp_path / "refused", variables=state.variables)
