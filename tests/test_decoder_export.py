"""Train, save and reload tiny decoder releases through their source layouts.

The export must preserve every bound or retained tensor and load in the declared reference.
Transformers ignores some prediction layers. The depth tests check those through their
own released composition or Dew's reload. tools/decoder_export_reference.py reproduces
the measurements, including gradients in each checkpoint's storage order.
"""


import dataclasses
import functools
import json
from pathlib import Path

import jax
import ml_dtypes
import numpy as np
import pytest
from interop_support import assert_restores, clearing_selections, reference_read, token_draw
from model_support import attending, cached_round_trips, encoded_form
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

from dew.interop import Pretrained, PretrainedDecoder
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


def test_a_bfloat16_source_exports_its_trained_float32_masters(tmp_path):
    """A bfloat16 checkpoint loads into float32 masters, and one training
    step leaves them between bfloat16 values. The export writes each weight
    at its leaf's float32 width, so the reload holds the trained masters bit
    for bit; only the int64 token-to-expert tables keep their stored width."""
    fixture = FIXTURES / "deepseek-v4-tiny"
    directory = tmp_path / "bfloat16"
    save_hf_layout({name: tensor.astype(ml_dtypes.bfloat16) if tensor.dtype == np.float32 else tensor
                    for name, tensor in load_shards(fixture).items()},
                   json.loads((fixture / "config.json").read_text()), directory)
    (directory / "input_ids.npy").write_bytes((fixture / "input_ids.npy").read_bytes())
    source, _, trained, reloaded = tool.trained_export(
        directory, tmp_path / "export", functools.partial(tool.train, CASES["deepseek_v4"]))

    assert source.weight_layouts, "deepseek_v4 writes its export through the source layout"
    stored = load_shards(directory)
    for name, tensor in load_shards(tmp_path / "export").items():
        assert tensor.dtype == (np.float32 if stored[name].dtype == ml_dtypes.bfloat16
                                else stored[name].dtype), name
    assert_restores(source.model, trained, reloaded)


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


@attending("reference")
def test_mxfp4_source_reexports_the_trained_experts_and_preserves_float_tensors(tmp_path):
    """A GPT OSS source shipped MXFP4 writes its trained experts back as
    blocks and scales the released reader decodes, and every float tensor
    -- biases, router, sinks, embeddings -- as itself."""
    import torch
    from safetensors.numpy import load_file
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    from dew.interop.codecs import MXFP4

    source = FIXTURES / "gpt-oss-tiny"
    tensors = load_file(str(source / "model.safetensors"))
    stems = tuple(name for name in tensors if name.endswith((".experts.gate_up_proj", ".experts.down_proj")))
    packed = encoded_form(MXFP4, tensors, stems)
    config = json.loads((source / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "mxfp4"}
    directory = tmp_path / "source"
    save_hf_layout(packed, config, directory)
    loaded = Pretrained.load(directory, dtype="float32")
    ids = np.load(source / "input_ids.npy")
    state = tool.train(tool.Case("gpt_oss", "gpt-oss-tiny"), loaded, ids)
    destination = tmp_path / "export"
    loaded.save(destination, variables=state.variables)
    emitted = load_file(str(destination / "model.safetensors"))
    assert set(emitted) == set(packed)
    assert json.loads((destination / "config.json").read_text()) == config
    decoded = {name: value for name, value in emitted.items()
               if not name.endswith(("_blocks", "_scales"))}
    for stem in stems:
        decoded[stem] = convert_moe_packed_tensors(
            torch.from_numpy(emitted[stem + "_blocks"]),
            torch.from_numpy(emitted[stem + "_scales"])).float().numpy()
    assert any(not np.array_equal(decoded[layout.name], layout.export(loaded.variables))
               for layout in loaded.weight_layouts if layout.name in stems)
    for layout in loaded.weight_layouts:
        if layout.name not in stems:
            np.testing.assert_array_equal(decoded[layout.name], layout.export(state.variables))
    plain_directory = tmp_path / "decoded"
    plain_config = {name: value for name, value in config.items() if name != "quantization_config"}
    save_hf_layout(decoded, plain_config, plain_directory)
    plain = Pretrained.load(plain_directory, dtype="float32")
    reloaded = Pretrained.load(destination, dtype="float32")
    np.testing.assert_array_equal(tool.logits(plain, plain.variables, ids),
                                  tool.logits(reloaded, reloaded.variables, ids))
    missing = dataclasses.replace(loaded, quantized={})
    with pytest.raises(ValueError):
        missing.save(tmp_path / "missing-provenance", variables=state.variables)


def glm5_native_export_case(variant):
    import jax.numpy as jnp
    from flax.core import unfreeze

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.dsa_kpool import KPoolSparseAttentionMixer
    from dew.nn.kda import KimiDeltaAttentionMixer

    source = Pretrained.load(FIXTURES / "glm5-next-tiny", dtype="float32")
    model, variables = source.model, unfreeze(dict(source.variables))
    assert isinstance(model, CausalTransformer)
    params = variables["params"]
    if variant == "native_geometry":
        assert model.kinds is not None
        kinds = dict(model.kinds)
        linear, sparse = kinds["linear_attention"].mixer, kinds["full_attention"].mixer
        assert isinstance(linear, KimiDeltaAttentionMixer) and isinstance(sparse, KPoolSparseAttentionMixer)
        kinds["linear_attention"] = dataclasses.replace(
            kinds["linear_attention"], mixer=dataclasses.replace(linear, linear_lower_bound=None))
        kinds["full_attention"] = dataclasses.replace(
            kinds["full_attention"], mixer=dataclasses.replace(
                sparse, index_kpool=3, index_topk=6, index_kpool_always_select_tail=False))
        assert model.mixture is not None
        model = model.clone(
            kinds=kinds,
            tie_embeddings=True,
            index_share_for_mtp_iteration=False,
            mixture=dataclasses.replace(model.mixture, layers=(1, 3, 4), norm_topk_prob=False),
        )
        del params["lm_head"]
        params["layers_1"]["mlp"] = jax.tree.map(lambda leaf: leaf, params["layers_4"]["mlp"])
        variables["moe"]["layers_1"] = jax.tree.map(lambda leaf: leaf, variables["moe"]["layers_4"])
        for block in (params["layers_3"], params["mtp_0"]["block"]):
            indexer = block["self_attn"]["indexer"]
            ape = indexer["index_kpool_compress_ape"]
            indexer["index_kpool_compress_ape"] = jnp.concatenate([ape, ape[:1]], axis=0)
    elif variant == "dense":
        model = model.clone(mixture=None, num_nextn_predict_layers=0, index_share_for_mtp_iteration=False)
        for index in (3, 4):
            params[f"layers_{index}"]["mlp"] = jax.tree.map(lambda leaf: leaf, params["layers_0"]["mlp"])
        del params["mtp_0"]
        del variables["moe"]
    params["norm"]["scale"] = params["norm"]["scale"] * jnp.float32(1.125)
    for index in range(model.num_layers):
        for site in ("attn_hc", "ffn_hc"):
            params[f"layers_{index}"][site]["scale"] = (
                params[f"layers_{index}"][site]["scale"] * jnp.float32(0.8) + jnp.float32(0.1))
    if model.num_nextn_predict_layers:
        params["mtp_0"]["final_norm"]["scale"] = params["mtp_0"]["final_norm"]["scale"] * jnp.float32(1.25)
    if "moe" in variables:
        variables["moe"] = jax.tree.map(
            lambda leaf: leaf + jnp.linspace(-0.01, 0.01, leaf.size, dtype=leaf.dtype).reshape(leaf.shape),
            variables["moe"])
    ids = np.load(FIXTURES / "glm5-next-tiny" / "input_ids.npy")
    return model, variables, ids


def glm5_exported(variant: str, directory: Path):
    """`variant`'s GLM-5 decoder (`glm5_native_export_case`), its variables and ids, written standalone to
    `directory` with its caches' collections (`PretrainedDecoder.from_model`) and loaded back."""

    model, variables, ids = glm5_native_export_case(variant)
    cache = model.apply(variables, ids.shape[0], method="init_cache", mutable=["cache"])[1]
    if model.num_nextn_predict_layers:
        cache = model.apply({**variables, **cache}, ids.shape[0], method="init_mtp_cache",
                            mutable=["cache"])[1]
    PretrainedDecoder.from_model(model, {**variables, **cache}).save(directory)
    return model, variables, ids, Pretrained.load(directory, dtype="float32")


GLM5_EXPORT_SEEDS = {"released": 16, "native_geometry": 8, "dense": 16}
"""Each standalone GLM-5 export's declared draws of ids for transformers' read of it (check 1), sized by
`seeds_for` paired with Dew's logits on an AMD host."""


@pytest.fixture(scope="module")
@attending("reference")
def glm5_exports(workspace):
    """Each GLM-5 variant written standalone once (`glm5_exported`) and its directory, shared by the tests
    reading it, which a group keyed by the variant holds together (`shared_setup`)."""
    made = {}

    def exported(variant: str):
        if variant not in made:
            directory = workspace / f"glm5-{variant}"
            made[variant] = (*glm5_exported(variant, directory), directory)
        return made[variant]
    return exported


@attending("reference")
@pytest.mark.shared_setup("glm5_standalone", by=r"[a-z_]+")
@pytest.mark.parametrize("variant", ["released", "native_geometry", "dense"])
def test_standalone_glm5_export_preserves_native_and_source_computation(variant, glm5_exports):
    """A GLM-5 decoder written standalone reloads to itself, its model and every leaf
    (`interop_support.assert_restores`), and transformers' read of the export is on par with its logits over
    drawn ids (check 1, transformers in float64 the truth); its prediction depths' logits and drafts are
    the next tests', apart so each fits its group (ledger 4287), the variant's export written once for the
    three (`glm5_exports`)."""
    model, variables, ids, restored, directory = glm5_exports(variant)
    assert_restores(model, variables, restored)
    forward = jax.jit(model.apply)
    label = f"GLM-5 {variant} export read by transformers"
    drawn = token_draw(0x615, int(ids.max()) + 1, ids.shape, low=int(ids.min()))
    # A routed variant's draws redrawn clear of its routing's ties; the dense one routes nothing to clear.
    draw = drawn if model.mixture is None else clearing_selections(restored, drawn, label)
    assert_as_exact(as_given(lambda tokens: np.asarray(forward(variables, tokens), np.float64)),
                    reference_read(CASES["glm5_next"], directory, wide=False), draw, label,
                    seeds=GLM5_EXPORT_SEEDS[variant],
                    truth_fn=reference_read(CASES["glm5_next"], directory, wide=True))
    written = json.loads((directory / "config.json").read_text())
    assert written["index_share_for_mtp_iteration"] == model.index_share_for_mtp_iteration


@pytest.mark.parametrize("kind", ["full_attention", "sliding_attention"])
def test_a_mimo_decoder_whose_one_layer_kind_turns_under_a_yarn_ramp_exports_and_reloads(tmp_path, kind):
    """MiMo-V2-Flash states a rotary a layer kind: a decoder loaded with one kind's under a YaRN ramp, written
    from its model alone, reloads to itself, that kind's ramp and the other's plain rotary."""
    release, source = FIXTURES / "mimo-v2-flash-tiny", tmp_path / "source"
    source.mkdir()
    for file in release.iterdir():
        (source / file.name).symlink_to(file.resolve())
    config = json.loads((release / "config.json").read_text())
    config["rope_parameters"][kind].update(
        rope_type="yarn", factor=4.0, original_max_position_embeddings=12, attention_factor=1.25)
    (source / "config.json").unlink()
    (source / "config.json").write_text(json.dumps(config))
    loaded = Pretrained.load(source, dtype="float32")
    ramped = {name: loaded.model.kind_of(name).rope_scaling for name in config["rope_parameters"]}
    assert [name for name, ramp in ramped.items() if ramp is not None] == [kind]
    PretrainedDecoder.from_model(loaded.model, loaded.variables).save(tmp_path / "written")
    assert_restores(loaded.model, loaded.variables, Pretrained.load(tmp_path / "written", dtype="float32"))
