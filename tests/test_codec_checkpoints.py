"""Real checkpoint formats through Dew's public load, forward, export and reload."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import NVFP4_QDQ_CASES, assert_same_stored_tensors
from model_support import attending
from recorded_runs import assert_arms_as_recorded

from dew.interop import Pretrained
from dew.interop.safetensors_io import read_weights
from dew.registry import ModelConfig

CODECS = Path(__file__).parent / "fixtures" / "codecs"

def drawing(name: str):
    """`draw(seed)` of checkpoint `name`: two rows of ids over its vocabulary, as long as its stored ids."""
    directory = CODECS / name
    vocab = json.loads((directory / "config.json").read_text())["vocab_size"]
    with np.load(directory / "reference.npz") as reference:
        shape = reference["ids"].shape

    def draw(seed: int) -> dict[str, np.ndarray]:
        return {"ids": np.random.default_rng([47, seed]).integers(0, vocab, shape).astype(np.int32)}
    return draw

def computing(name: str):
    """`dew(dtype, inputs)` of checkpoint `name`: its logits at `dtype` through Dew's public load, the model
    rebuilt in float64 for a float64 run (`ModelConfig.with_dtype`) over the same decoded weights."""
    loaded = Pretrained.load(CODECS / name, dtype="float32")
    wide = ModelConfig.from_model(loaded.model).with_dtype("float64").build()

    def dew(dtype, inputs) -> dict:
        model = loaded.model if dtype == jnp.float32 else wide
        variables = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype) if jnp.issubdtype(
            jnp.asarray(leaf).dtype, jnp.floating) else leaf, loaded.variables)
        return {"logits": model.apply(variables, inputs["ids"])}
    return dew


RECORDED = ("modelopt/tiny", "modelopt/mixed", "storage/fp8", "storage/nvfp4",
            *(f"nvfp4_qdq/{kind}" for kind in NVFP4_QDQ_CASES))
"""Every checkpoint, recorded over drawn ids by its author's own CPU forward, where Dew's arm runs:
compressed-tensors' reader (tools/codec_worker.py) and ModelOpt's (tools/modelopt_worker.py, rows 4741 and
5244)."""

CODEC_SEEDS = dict.fromkeys(RECORDED, 8)
"""Each checkpoint's declared seeds, sized by `seeds_for` paired as its recording confirmed them."""

def site(name: str) -> str:
    """tools/venv_reference.py's site of checkpoint `name`: `codec-<family>-<kind>`."""
    return "codec-" + name.replace("/", "-")

def pipeline_arms(name: str):
    """tools/venv_reference.py's site of checkpoint `name`: its recording, draw, Dew run and leaf."""
    return CODECS / name / "recording.npz", drawing(name), computing(name), ("logits",)


@attending("reference")
@pytest.mark.parametrize("name", RECORDED)
def test_a_quantized_checkpoint_computes_its_reference(name):
    """Hold logits to the format author's own CPU forward on the same files."""
    assert_arms_as_recorded(pipeline_arms(name), site(name), CODEC_SEEDS[name], f"{name} logits")
    if name == "nvfp4_qdq/unrounded":
        from dew.nn.kernels.generation import run_precision
        from dew.nn.numerics import ACCURATE
        from dew.quantization import InputQuantizer

        # Code 1 exposes the local scale directly: the backend's own division of the group's peak by six.
        peak = np.linspace(1, 6, 256, dtype=np.float32)
        rows = np.column_stack((peak, np.tile((peak / 6)[:, None], (1, 15))))
        quantize = jax.jit(InputQuantizer.nvfp4(1.0, e4m3_scale=False).qdq)
        np.testing.assert_array_equal(quantize(rows)[:, 1], jax.jit(lambda x: x / 6)(peak))
        # Under the accurate forms every quotient is IEEE division's: a block of 5 and 0.625 takes the scale
        # RN(5 / 6), over which 0.625 is past E2M1's midpoint 0.75 and codes 1, the scale itself decoded,
        # where the backend's 5 RN(1 / 6) put it below and coded 0.5.
        block = np.zeros((1, 16), np.float32)
        block[0, :2] = (5.0, 0.625)
        with run_precision(ACCURATE):
            np.testing.assert_array_equal(quantize(block)[0, 1], np.float32(5) / np.float32(6))


PACKED_MLP = ("gate_proj", "up_proj", "down_proj")
"""The Linears `_w4a16_qwen3` stores as ModelOpt W4A16_NVFP4."""

PACKED_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
"""The attention's Linears `_w4a16_qwen3` stores as W4A16_NVFP4 too where asked, beside their biases."""


def _w4a16_qwen3(directory: Path, attention: bool = False, untied: float | None = None,
                 activations: bool = False, *, experts: int = 0, width: int = 256, heads: int = 4) -> Path:
    """Qwen3 with packed MLP weights, optionally packed attention and head.
    When activations are quantized, store a separate scale for every linear input."""
    import ml_dtypes
    from safetensors.numpy import save_file

    inner, kv, head = 256, 2, 64
    rng = np.random.default_rng(0x11674 if experts else 0x8550)
    bf16 = ml_dtypes.bfloat16

    def dense(*shape):
        return (rng.standard_normal(shape) * 0.05).astype(bf16)

    layer = "model.layers.0."
    tensors = {"model.embed_tokens.weight": dense(96, width), "model.norm.weight": np.ones(width, bf16),
               layer + "input_layernorm.weight": np.ones(width, bf16),
               layer + "post_attention_layernorm.weight": np.ones(width, bf16),
               layer + "self_attn.q_norm.weight": np.ones(head, bf16),
               layer + "self_attn.k_norm.weight": np.ones(head, bf16),
               layer + "self_attn.q_proj.weight": dense(heads * head, width),
               layer + "self_attn.k_proj.weight": dense(kv * head, width),
               layer + "self_attn.v_proj.weight": dense(kv * head, width),
               layer + "self_attn.o_proj.weight": dense(width, heads * head)}
    if experts:
        tensors[layer + "mlp.gate.weight"] = dense(experts, width)
    scopes = [f"mlp.experts.{i}" for i in range(experts)] if experts else ["mlp"]
    packed = {f"{scope}.{name}": shape for scope in scopes for name, shape in zip(
        PACKED_MLP, ((inner, width), (inner, width), (width, inner)), strict=True)}
    if attention:
        packed |= {f"self_attn.{name}": tensors[f"{layer}self_attn.{name}.weight"].shape
                   for name in PACKED_ATTENTION}
        tensors |= {f"{layer}self_attn.{name}.bias": dense(packed[f"self_attn.{name}"][0])
                    for name in PACKED_ATTENTION}
    stems = {f"{layer}{name}.weight": shape for name, shape in packed.items()}
    if untied is not None:
        stems["lm_head.weight"] = (96, width)
    for stem, (outputs, inputs) in stems.items():
        tensors[stem] = rng.integers(0, 256, (outputs, inputs // 2)).astype(np.uint8)
        scales = rng.uniform(0.25, 4, (outputs, inputs // 16))
        if stem == "lm_head.weight":
            # Its first value 1.5 (E2M1's code 3) under a block scale of 0.25: a product of more bits than a
            # subnormal holds under a tensor scale near the least normal; its 17th 6 (code 7) and 19th 1
            # (code 2) under a block scale of 128: past float32's largest finite under one of 2^119 and of
            # 2^122 (row 11740's review).
            tensors[stem][0, 0] = (tensors[stem][0, 0] & 0xF0) | 3
            scales[0, 0] = 0.25
            tensors[stem][0, 8] = (tensors[stem][0, 8] & 0xF0) | 7
            tensors[stem][0, 9] = (tensors[stem][0, 9] & 0xF0) | 2
            scales[0, 1] = 128
        tensors[stem + "_scale"] = scales.astype(ml_dtypes.float8_e4m3fn)
        overall = untied if stem == "lm_head.weight" else rng.uniform(0.002, 0.02)
        tensors[stem + "_scale_2"] = np.asarray(overall, np.float32)
        if activations:
            tensors[stem.removesuffix("weight") + "input_scale"] = np.asarray(rng.uniform(0.001, 0.004),
                                                                               np.float32)
    config = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": width,
              "intermediate_size": inner, "num_hidden_layers": 1, "num_attention_heads": heads,
              "num_key_value_heads": kv, "head_dim": head, "hidden_act": "silu", "vocab_size": 96,
              "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "tie_word_embeddings": untied is None,
              "attention_bias": attention, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
              "layer_types": ["full_attention"], "dtype": "bfloat16",
              "quantization_config": {"quant_method": "modelopt",
                                      "quant_algo": "NVFP4" if activations else "W4A16_NVFP4",
                                      "producer": {"name": "modelopt", "version": "0.47.0"}}}
    if experts:
        config.update(architectures=["Qwen3MoeForCausalLM"], model_type="qwen3_moe",
                      moe_intermediate_size=inner, num_experts=experts, num_local_experts=experts,
                      num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config))
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    return directory


@attending("reference")
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("layout", ["native", "hf", "ternary", "w4a4"])
def test_a_checkpoint_with_coded_embeddings_releases_its_logits(tmp_path, layout):
    """A native release keeps the codes and projection depths. A Hugging Face
    release writes the embedding its decoder reads, including a tied head.
    """
    from dew._cli.main import main
    from dew.checkpoints import Checkpoints
    from dew.interop.drawn import initialized
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels.formats import NvFp4
    from dew.objectives.lm import LMObjective
    from dew.quantization import QUANTIZATION, frozen_storage
    from dew.state import TrainState

    if layout == "w4a4":
        source = _w4a16_qwen3(tmp_path / "modelopt", activations=True)
        decoder = Pretrained.load(source, dtype="bfloat16", packed_weights=True)
        # A direct source write has the original input codec. The run's
        # inferred Qwen3 format has no equivalent to it.
        exported = decoder.export()
        original = read_weights(source)
        for name in PACKED_MLP:
            scale = f"model.layers.0.mlp.{name}.input_scale"
            np.testing.assert_array_equal(exported[scale], original[scale])
        model, variables = decoder.model, decoder.variables
    elif layout != "hf":
        from dew.nn.kernels.formats import Bf16Window, TernaryWeights

        if layout == "native":
            model = CausalTransformer(emb_features=256, num_layers=1, num_heads=2, vocab_size=96,
                                      max_seq_len=16, mlp_features=32, mlp="swiglu", attention_bias=False,
                                      dtype="bfloat16", parallel_residual=True, shared_parallel_norm=True,
                                      head_bias=True, position_embedding="learned")
        else:
            # This decoder's fields alone fit Qwen3. A ternary projection
            # changes how it reads tokens, not just its kernel values.
            decoder = Pretrained.load(CODECS.parent / "hf/qwen3-tiny", dtype="bfloat16")
            model = decoder.model.clone(emb_features=256, head_dim=64)
        variables = initialized(model, jax.random.key(0))
        layer = variables["params"]["layers_0"]
        down = NvFp4.quantized(layer["mlp"].pop("down_proj")["kernel"])
        q = layer["self_attn"].pop("q_proj")["kernel"]
        k = layer["self_attn"].pop("k_proj")["kernel"]
        attention = {"q_proj": {"kernel": Bf16Window.of(q.astype(jnp.bfloat16))},
                     "k_proj": {"kernel": TernaryWeights.of(k, scale=jnp.full((k.shape[-1],), 0.04))}}
        variables[QUANTIZATION] = {"layers_0": {"mlp": {"down_proj": {"kernel": down}},
                                                "self_attn": attention}}
    else:
        decoder = Pretrained.load(CODECS.parent / "hf/qwen3-tiny", dtype="float32")
        model, variables = decoder.model, decoder.variables
    coded = frozen_storage(model, variables, jnp.ones((1, 8), jnp.int32), tables=("embed_tokens",))
    objective = LMObjective(model, seq_len=8, variables=coded)
    one = jnp.asarray(1, jnp.int32)
    state = TrainState(step=one, microstep=one, updates=one, variables=coded, opt_state=(),
                       ema=None, key=jax.random.key(0), scale=None, window_size=one)
    source, export = tmp_path / "run", tmp_path / "release"
    with Checkpoints(str(source)) as checkpoints:
        checkpoints.save(1, state, artifact=objective.inference_record())
    assert main(["export", str(source), str(export)]) == 0

    released = Pretrained.load(export, dtype=model.dtype)
    if layout != "hf":
        shapes = Pretrained.load(export, dtype=model.dtype, weights=False)
        assert jax.tree.structure(shapes.variables) == jax.tree.structure(coded)
        jax.tree.map(np.testing.assert_array_equal, released.variables, coded)
        from dew.distributed.placement import Layout, MeshSpec
        from dew.inference.models import ReleasedRun

        mesh, placement = MeshSpec(tensor=2), Layout(min_shard=1)
        placed = Pretrained.load(export, dtype=model.dtype, mesh=mesh, layout=placement)
        saved = ReleasedRun.of(export)
        host = saved.variables(ema=None, on_host=True)
        deferred = saved.placement(mesh=mesh, layout=placement).place(host)
        for tree in (placed.variables, deferred):
            planes = tree[QUANTIZATION]
            checked = [planes["embed_tokens"]]
            if layout != "w4a4":
                checked.append(planes["layers_0"]["self_attn"])
            for plane in jax.tree.leaves(checked):
                assert plane.sharding.shard_shape(plane.shape) == (plane.shape[0] // 2, *plane.shape[1:])
    else:
        table = coded[QUANTIZATION]["embed_tokens"]["embedding"]
        np.testing.assert_array_equal(read_weights(export)["model.embed_tokens.weight"], table.decoded())
    ids = jnp.asarray([[2, 7, 4, 3, 2]], jnp.int32)
    np.testing.assert_array_equal(released.model.apply(released.variables, ids), model.apply(coded, ids))
    if layout == "ternary":
        from dew.interop.decoder_parts import ExportRefused
        from dew.interop.pretrained import PretrainedDecoder

        bundle = PretrainedDecoder.from_model(model, variables)
        with pytest.raises(ExportRefused):
            bundle.export()


@pytest.mark.mesh(devices=2)
def test_mixtral_mxfp8_members_bind_their_native_expert_slots(tmp_path):
    """Mixtral stores gate, down and up as w1, w2 and w3. Serve the gate
    packed, keep a partially packed up projection dense, and write the
    original gate planes back through their source names.
    """
    from safetensors.numpy import save_file

    from dew.interop.codecs import quantize_fp8_blocks
    from dew.nn.kernels.formats import MxFp8Bank
    from dew.quantization import QUANTIZATION

    fixture = CODECS.parent / "hf/mixtral-tiny"
    config = json.loads((fixture / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [1, 32],
                                     "scale_fmt": "ue8m0"}
    tensors = dict(read_weights(fixture))
    count = config["num_local_experts"]
    gates = []
    for expert in range(count):
        stem = f"model.layers.0.block_sparse_moe.experts.{expert}."
        gates.append(stem + "w1.weight")
        for name in (gates[-1], stem + "w3.weight") if expert else (gates[-1],):
            codes, scales = quantize_fp8_blocks(tensors[name], (1, 32), ue8m0=True)
            tensors[name], tensors[name + "_scale_inv"] = codes, scales
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(tensors, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    for read in (False, True):
        loaded = Pretrained.load(tmp_path, dtype="bfloat16", packed_weights=True, weights=read)
        bank = loaded.variables[QUANTIZATION]["layers_0"]["mlp"]["experts"]["gate_proj"]["kernel"]
        assert isinstance(bank.checked(), MxFp8Bank)
        dense = loaded.variables["params"]["layers_0"]["mlp"]["experts"]
        assert "gate_proj" not in dense and dense["up_proj"]["kernel"].shape[0] == count
        if read:
            np.testing.assert_array_equal(np.asarray(bank.codes), np.stack([tensors[name] for name in gates]))
            published = loaded.export()
            members = [part for name in gates for part in (name, name + "_scale_inv")]
            assert_same_stored_tensors({name: np.asarray(published[name]) for name in members},
                                       {name: tensors[name] for name in members})
    with pytest.raises(ValueError):
        Pretrained.load(tmp_path, dtype="float32", packed_weights=True, weights=False)

    # One floating scale cannot be decided by its header. The entire
    # projection decodes, including peers holding representable powers.
    from dew.config import RunConfig, SourceOptions, TrainerConfig
    from dew.config.trainer import SOURCE_SHAPES

    tensors[gates[0] + "_scale_inv"][0, 0] = 3
    save_file(tensors, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    trainer = TrainerConfig(name="adapted", checkpoint_dir=str(tmp_path))
    run = RunConfig(trainer=trainer, source=SourceOptions(packed_weights=True))
    wide = Pretrained.load(tmp_path, dtype="float32", packed_weights=True)
    token = SOURCE_SHAPES.set(True)
    try:
        ahead = Pretrained.load(tmp_path, dtype="float32", **run.source_keywords(frozen=True))
    finally:
        SOURCE_SHAPES.reset(token)
    assert jax.tree.structure(ahead.variables) == jax.tree.structure(wide.variables)
    _direct_shapes(tmp_path, wide)
    np.testing.assert_array_equal(
        wide.variables["params"]["layers_0"]["mlp"]["experts"]["gate_proj"]["kernel"][0, :32, 0],
        tensors[gates[0]][0, :32].astype(np.float32) * 3)
    name = gates[0].replace(".w1.", ".w3.")
    tensors[name], tensors[name + "_scale_inv"] = quantize_fp8_blocks(tensors[name], (1, 32), ue8m0=True)
    save_file(tensors, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    live = Pretrained.load(tmp_path, dtype="bfloat16", **run.source_keywords(frozen=True))
    with trainer.checkpoints("adapted") as checkpoints:
        checkpoints.save(1, {"variables": live.variables})
    resumed = trainer.read_resume("adapted", lambda _: Pretrained.load(tmp_path, dtype="bfloat16",
                                                                **run.source_keywords(frozen=True)))
    assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(resumed.variables))
    assert jax.tree.structure(resumed.variables) == jax.tree.structure(live.variables)
    assert resumed.quantized_dtypes == live.quantized_dtypes
    with trainer.checkpoints("adapted") as checkpoints:
        restored, _ = checkpoints.restore({"variables": resumed.variables}, step=1)
    jax.tree.map(np.testing.assert_array_equal, restored["variables"], live.variables)
    experts = restored["variables"][QUANTIZATION]["layers_0"]["mlp"]["experts"]
    assert isinstance(experts["up_proj"]["kernel"], MxFp8Bank)

    # A coded lookup has its own tree and no digest field. Source-free
    # shape planning, placement and a host read must all retain the node.
    from dew.quantization import frozen_storage

    coded = frozen_storage(live.model, live.variables, jnp.ones((1, 2), jnp.int32), tables=("embed_tokens",))
    with trainer.checkpoints("adapted") as checkpoints:
        checkpoints.save(2, {"variables": coded})
        checkpoints.wait()
        shaped = checkpoints.stored(2)["variables"]
        plain, _ = checkpoints.restore(None, step=2)
        placed, _ = checkpoints.restore({"variables": shaped}, step=2)
    tokens = jnp.asarray([[1, 2]], dtype=jnp.int32)
    logits = jax.jit(live.model.apply)
    expected = logits(coded, tokens)
    for tree in (plain["variables"], placed["variables"]):
        np.testing.assert_array_equal(logits(tree, tokens), expected)
    _average_mixtral(tmp_path, live, coded, tokens)


def _average_mixtral(tmp_path, live, coded, tokens):
    """The up projection is packed in one run, dense and zero in the other."""
    import optax

    from dew.checkpoints import Checkpoints, averaged
    from dew.objectives.lm import LMObjective
    from dew.quantization import QUANTIZATION, decoded_packed
    from dew.training import Layout, MeshSpec, Trainer

    dense = decoded_packed(live.variables)
    up = dense["params"]["layers_0"]["mlp"]["experts"]["up_proj"]
    kernel = up["kernel"]
    up["kernel"] = np.zeros_like(kernel)
    paths = [tmp_path / "packed", tmp_path / "dense"]
    for path, tree in zip(paths, (coded, dense), strict=True):
        objective = LMObjective(live.model, 7, variables=tree, ema_decay=None)
        state = Trainer(objective, optax.sgd(0.01), key=1).initial_state()
        with Checkpoints(str(path)) as checkpoints:
            checkpoints.save(0, state, artifact=objective.inference_record())
            checkpoints.wait()
    mean = averaged(paths, ema=False, mesh=MeshSpec(fsdp=2), layout=Layout(min_shard=1))
    actual = mean.variables["params"]["layers_0"]["mlp"]["experts"]["up_proj"]["kernel"]
    assert not actual.is_fully_replicated
    np.testing.assert_array_equal(actual, kernel / 2)
    embedding = coded[QUANTIZATION]["embed_tokens"]["embedding"].decoded()
    midpoint = (np.asarray(embedding) + np.asarray(dense["params"]["embed_tokens"]["embedding"])) / 2
    up["kernel"] = kernel / 2
    dense["params"]["embed_tokens"]["embedding"] = midpoint
    jax.tree.map(np.testing.assert_array_equal, mean.variables, dense)
    # Products must take the same FSDP reductions on both sides.
    placed = jax.tree.map(lambda leaf, value: jax.device_put(value, leaf.sharding), mean.variables, dense)
    applied = jax.jit(mean.model.build().apply)(mean.variables, tokens)
    np.testing.assert_array_equal(applied, jax.jit(live.model.apply)(placed, tokens))


def _direct_shapes(source, wide):
    """An expert projection with even one non-power scale stays dense at either product dtype."""
    for dtype in ("bfloat16", "float32"):
        shapes = Pretrained.load(source, dtype=dtype, packed_weights=True, weights=False)
        live = wide if dtype == "float32" else Pretrained.load(source, dtype=dtype, packed_weights=True)
        assert jax.tree.map(lambda x: (x.shape, x.dtype), shapes.variables) == jax.tree.map(
            lambda x: (x.shape, x.dtype), live.variables)
