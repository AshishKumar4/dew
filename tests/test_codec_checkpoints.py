"""Real checkpoint formats through Dew's public load, forward, export and reload."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import NVFP4_QDQ_CASES, assert_same_stored_tensors, nvfp4_qdq_case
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


E2M1_VALUES = np.asarray([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
"""Each E2M1 code's value, its sign bit 3, code 8 read as +0 (ModelOpt's reader's)."""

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


W4A4_SEEDS = 8
"""The draws check 1 declares for a W4A4 source's packed logits (`seeds_for`'s, sized on armada)."""


@attending("reference")
def test_a_modelopt_sources_w4a4_linears_served_packed_quantize_their_inputs_as_decoded_ones_do(tmp_path):
    """Packed and decoded weights use the same input scales. Changing a scale must move
    logits. Refuse compute dtypes that would round the quantized rows twice."""
    from flax.traverse_util import flatten_dict, unflatten_dict
    from reference_error import as_given, assert_as_exact

    from dew.nn.kernels.formats import NvFp4
    from dew.quantization import INPUT_SCALES, QUANTIZATION

    source = _w4a16_qwen3(tmp_path / "source", activations=True)
    packed = Pretrained.load(source, dtype="bfloat16", packed_weights=True)
    decoded = Pretrained.load(source, dtype="bfloat16")
    held = flatten_dict(dict(packed.variables[QUANTIZATION]), is_leaf=lambda _, leaf: isinstance(leaf, NvFp4))
    banks = {path[:-1] for path, leaf in held.items() if isinstance(leaf, NvFp4)}
    scales = {path[:-1]: np.asarray(leaf) for path, leaf in held.items() if path[-1] == INPUT_SCALES["nvfp4"]}
    assert sorted(path[-1] for path in banks) == sorted(PACKED_MLP) and set(scales) == banks
    stored = flatten_dict(dict(decoded.variables[QUANTIZATION]))
    for site, scale in scales.items():
        np.testing.assert_array_equal(scale, np.asarray(stored[(*site, INPUT_SCALES["nvfp4"])]))

    def draw(seed: int):
        return (jax.random.randint(jax.random.key(seed), (2, 8), 0, 96),)

    exact = jax.jit(decoded.model.clone(dtype="float64").apply)

    @as_given
    def truth(tokens):
        # The source's input QDQ computes its scales in fp32 by its format (`quantization.nvfp4_input_qdq`):
        # a stated rounding, which the gate reads only as casts; every other operation float64.
        with jax.enable_x64(new_val=True):
            variables = jax.tree.map(lambda leaf: np.asarray(leaf, np.float64) if np.issubdtype(
                np.asarray(leaf).dtype, np.floating) else np.asarray(leaf), decoded.variables)
            return np.asarray(exact(variables, np.asarray(tokens)))

    served = jax.jit(packed.model.apply)
    assert_as_exact(lambda tokens: served(packed.variables, tokens),
                    jax.jit(lambda tokens: decoded.model.apply(decoded.variables, tokens)), draw,
                    "a ModelOpt W4A4 model served packed", seeds=W4A4_SEEDS, truth_fn=truth)
    # A power of two moves no product: E4M3 local scales take it exactly. 1.37 moves their rounding.
    moved = {path: (leaf * np.float32(1.37) if path[-1] == INPUT_SCALES["nvfp4"] and path[-2] == "down_proj"
                    else leaf) for path, leaf in held.items()}
    rescaled = {**packed.variables, QUANTIZATION: unflatten_dict(moved)}
    tokens, = draw(0)
    changed = np.asarray(served(rescaled, tokens))
    assert not np.array_equal(changed, np.asarray(served(packed.variables, tokens)))
    packed.save(tmp_path / "calibrated", variables=rescaled)
    reread = Pretrained.load(tmp_path / "calibrated", dtype="bfloat16", packed_weights=True)
    np.testing.assert_array_equal(served(reread.variables, tokens), changed)
    with pytest.raises(ValueError):
        Pretrained.load(source, dtype="float32", packed_weights=True)


@attending("reference")
@pytest.mark.parametrize("stated", ["uniform", "table", "compressed-tensors"])
def test_a_w4a4_source_loaded_on_its_weights_alone_saves_those(stated, tmp_path):
    """A W4A4 source, ModelOpt's under one algorithm or a layer table, or compressed-tensors', loaded with
    `unrounded_inputs` reads no input scale, and saves as the same weights with none stored, in its format's
    words for them: a load of the release computes what it does, where the source's own load quantizes its
    inputs."""
    if stated == "compressed-tensors":
        source, _ = nvfp4_qdq_case("unrounded")
    else:
        source = _w4a16_qwen3(tmp_path / "source", activations=True)
    if stated == "table":
        config = json.loads((source / "config.json").read_text())
        config["quantization_config"].update(quant_algo="MIXED_PRECISION", quantized_layers={
            "model.layers.0.mlp": {"quant_algo": "NVFP4", "group_size": 16}})
        (source / "config.json").write_text(json.dumps(config))
    alone = Pretrained.load(source, dtype="bfloat16", unrounded_inputs=True)
    alone.save(tmp_path / "alone")
    written, source_names = set(read_weights(tmp_path / "alone")), set(read_weights(source))
    dropped = source_names - written
    assert written < source_names and all(
        name.endswith((".input_scale", ".input_global_scale")) for name in dropped), dropped
    reread, rounding = (Pretrained.load(each, dtype="bfloat16") for each in (tmp_path / "alone", source))
    vocab = json.loads((source / "config.json").read_text())["vocab_size"]
    tokens = jax.random.randint(jax.random.key(0), (2, 8), 0, vocab)
    logits, again, rounded = (np.asarray(each.model.apply(each.variables, tokens))
                              for each in (alone, reread, rounding))
    np.testing.assert_array_equal(again, logits)
    assert not np.array_equal(rounded, logits)


@attending("reference")
def test_a_modelopt_sources_w4a16_linears_served_packed_are_on_par_with_them_decoded(tmp_path):
    """A ModelOpt source's W4A16_NVFP4 Linears loaded packed (`Pretrained.load`'s `packed_weights`, row
    8550): each kernel an NVFP4 matrix in the `QUANTIZATION` collection, no parameter beside it, holding
    exactly the values its codes, block scales and global scale state (decoded, bitwise, against the
    stored tensors read here); the packed model's logits on par with the same model over those values
    decoded (check 1 in bf16, the truth the decoded model in float64); and its export the source's own
    bytes."""
    from flax.traverse_util import flatten_dict
    from reference_error import assert_as_exact, dew_path

    from dew.nn.kernels.formats import NvFp4
    from dew.quantization import QUANTIZATION, decoded_packed

    source = _w4a16_qwen3(tmp_path / "source")
    packed = Pretrained.load(source, dtype="bfloat16", packed_weights=True)
    banks = {path: bank for path, bank in flatten_dict(
        dict(packed.variables[QUANTIZATION]), is_leaf=lambda _, leaf: isinstance(leaf, NvFp4)).items()
        if isinstance(bank, NvFp4)}
    assert sorted(path[-2] for path in banks) == sorted(PACKED_MLP)
    assert all(path[-1] == "kernel" for path in banks)
    params = flatten_dict(dict(packed.variables["params"]))
    assert not set(banks) & set(params)
    stored = {name: np.asarray(value) for name, value in read_weights(source).items()}
    dense = decoded_packed(packed.variables)
    held = flatten_dict(dict(dense["params"]))
    for path in banks:
        stem = f"model.layers.0.mlp.{path[-2]}.weight"
        codes = stored[stem]
        values = E2M1_VALUES[np.stack([codes & 15, codes >> 4], axis=-1).reshape(codes.shape[0], -1)]
        scales = np.repeat(stored[stem + "_scale"].astype(np.float32), 16, axis=-1)
        expected = (values * scales * stored[stem + "_scale_2"]).T
        np.testing.assert_array_equal(np.asarray(held[path], np.float32).view(np.uint32),
                                      expected.view(np.uint32), err_msg=stem)

    def draw(seed: int):
        return (jax.random.randint(jax.random.key(seed), (2, 8), 0, 96),)

    truth = _decoded_truth(packed.model, dense)

    assert_as_exact(jax.jit(lambda tokens: packed.model.apply(packed.variables, tokens)),
                    dew_path(jax.jit(lambda tokens: packed.model.apply(dense, tokens))), draw,
                    "a ModelOpt W4A16 model served packed", seeds=8, truth_fn=truth)
    exported = packed.export()
    for name in PACKED_MLP:
        stem = f"model.layers.0.mlp.{name}.weight"
        parts = (stem, stem + "_scale", stem + "_scale_2")
        assert_same_stored_tensors({part: np.asarray(exported[part]) for part in parts},
                                   {part: stored[part] for part in parts})


def test_a_legacy_teachers_packed_projections_restore_their_own_input_dimensions(tmp_path, monkeypatch):
    """The teacher's embedding, query width and MLP width differ.
    Its checkpoint predates packed descriptors and exposes only the student at inference.
    """
    import orbax.checkpoint as ocp

    from dew.checkpoints._packed import _stored, typed_tree
    from dew.nn.kernels.formats import NvFp4
    from dew.quantization import QUANTIZATION, decoded_packed

    _legacy_frozen_teacher(tmp_path, monkeypatch)
    source = _w4a16_qwen3(tmp_path / "teacher", attention=True, untied=0.01, width=160, heads=6)
    teacher = Pretrained.load(source, dtype="bfloat16", packed_weights=True)
    nested = {"teacher": teacher.variables}
    tree = ocp.tree.serialize_tree(_stored(nested))
    expected = decoded_packed(teacher.variables)["params"]
    for root, supplied in (((), tree), (("variables", "teacher"), tree["teacher"])):
        read = typed_tree(supplied, {}, root=root)
        decoded = decoded_packed(read if root else read["teacher"])
        jax.tree.map(np.testing.assert_array_equal, decoded["params"], expected)

    # A six-head read with the output gate packed beside Q, and a
    # three-to-one grouped read with 64-wide keys and 32-wide values.
    for query, value, depth in ((768, 128, 384), (384, 64, 192)):
        shapes = {"q_proj": (160, query), "k_proj": (160, 128), "v_proj": (160, value),
                  "o_proj": (depth, 160)}
        attention = {name: {"kernel": NvFp4.quantized(jnp.ones(shape))} for name, shape in shapes.items()}
        raw = ocp.tree.serialize_tree(_stored({QUANTIZATION: {"self_attn": attention}}))
        found = typed_tree(raw, {}, root=("variables", "teacher"))
        actual = decoded_packed(found)["params"]["self_attn"]
        for name, shape in shapes.items():
            assert actual[name]["kernel"].shape == shape

    # A doubled four-head projection fits the very same stage as an
    # ordinary eight-head one. A zero tail even makes their bytes equal.
    from dew.checkpoints._packed import _unstored

    shapes = {"q_proj": (64, 256), "k_proj": (64, 64), "v_proj": (64, 64)}
    kernels = {name: {"kernel": NvFp4.quantized(jnp.ones(shape))} for name, shape in shapes.items()}
    for depth in (128, 256):
        output = jnp.arange(depth)[:, None] < 128
        kernels["o_proj"] = {"kernel": NvFp4.quantized(jnp.broadcast_to(output, (depth, 64)))}
        template = {QUANTIZATION: {"self_attn": kernels}}
        raw = ocp.tree.serialize_tree(_stored(template))
        restored = typed_tree(raw, {}, root=("variables", "teacher"))
        headers = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), restored)
        planes = _unstored(restored, headers)
        bound = _unstored(planes, template)
        assert jax.tree.structure(bound) == jax.tree.structure(template)
        raw["params"] = {"self_attn": {"o_proj": {"lora_A": jnp.ones((depth, 4))}}}
        adapted = typed_tree(raw, {}, root=("variables", "teacher"))
        assert adapted[QUANTIZATION]["self_attn"]["o_proj"]["kernel"].shape == (depth, 64)


def _legacy_frozen_teacher(tmp_path, monkeypatch):
    """The 256-wide teacher needs no padding. Both reads see the same weights."""
    import optax

    from dew import checkpoints as store
    from dew.objectives import DistillationObjective
    from dew.objectives.lm import LMObjective
    from dew.training import Trainer

    describe = store.step_record

    def earlier(*args, **kwargs):
        record = describe(*args, **kwargs)
        del record["packed"]
        return record

    teacher = Pretrained.load(_w4a16_qwen3(tmp_path / "exact"), dtype="bfloat16", packed_weights=True)
    task = DistillationObjective(LMObjective(teacher.model, 7),
                                 LMObjective(teacher.model, 7, variables=teacher.variables))
    state = Trainer(task, optax.sgd(0.01), key=0).initial_state()
    with store.Checkpoints(str(tmp_path / "run")) as checkpoints:
        with monkeypatch.context() as patch:
            patch.setattr(store, "step_record", earlier)
            checkpoints.save(0, state, artifact=task.inference_record())
            checkpoints.wait()
        host, _ = checkpoints.restore(None, 0)
        placed, _ = checkpoints.restore(state, 0)
    expected = state.variables["teacher"]
    for tree in (host["variables"]["teacher"], placed.variables["teacher"]):
        jax.tree.map(np.testing.assert_array_equal, tree, expected)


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
    from dew.quantization import QUANTIZATION, coded_tables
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
    coded = coded_tables(variables, sites=("embed_tokens",))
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


def test_an_untied_mxfp8_head_exposes_the_vocabulary_rows_its_planes_encode():
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.fake_quant import mxfp8_on_host
    from dew.nn.kernels.formats import MxFp8Bank
    from dew.quantization import QUANTIZATION

    model = CausalTransformer(emb_features=64, num_heads=2, num_layers=1, vocab_size=96,
                              max_seq_len=8, tie_embeddings=False, dtype="bfloat16")
    weights = jax.random.normal(jax.random.key(0), (64, 96))
    matrix = MxFp8Bank.of(weights)
    rows = mxfp8_on_host(np.asarray(matrix.codes), np.asarray(matrix.scales))
    pinned = weights.sharding.with_memory_kind("pinned_host")
    read = jax.jit(lambda bank: model.apply({QUANTIZATION: {"lm_head": {"kernel": bank}}},
                                           method=model.vocabulary_rows))
    for bank in (matrix, jax.device_put(matrix, pinned)):
        np.testing.assert_array_equal(read(bank), rows)

    from dew.interop.drawn import initialized
    from dew.lora import LoRA

    variables = initialized(model, jax.random.key(1))
    del variables["params"]["lm_head"]
    variables[QUANTIZATION] = {"lm_head": {"kernel": matrix}}
    adapted = LoRA(rank=2, modules=("lm_head",)).apply(model, variables, key=2)
    factors = adapted.variables["params"]["lm_head"]
    factors["lora_B"] = jnp.full_like(factors["lora_B"], 0.1)

    @jax.jit
    def projected(tree):
        table = adapted.model.apply(tree, method=adapted.model.vocabulary_rows)
        return table, adapted.model.apply(tree, jnp.asarray([[1, 2]], jnp.int32))

    resident = projected(adapted.variables)
    assert not np.array_equal(resident[0], rows)
    factors["lora_A"] = jax.device_put(factors["lora_A"], pinned)
    jax.tree.map(np.testing.assert_array_equal, projected(adapted.variables), resident)


def _decoded_truth(model, dense):
    """`model`'s float64 twin over the `dense` variables (a packed load's banks decoded), widened: the truth a
    packed model and its decoded twin are judged against."""
    wide = ModelConfig.from_model(model).with_dtype("float64").build()

    def truth(tokens):
        # Widened where the truth runs, under its float64.
        variables = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64) if jnp.issubdtype(
            jnp.asarray(leaf).dtype, jnp.floating) else leaf, dense)
        return wide.apply(variables, tokens)

    return truth



@attending("reference")
@pytest.mark.parametrize("experts", [0, 4], ids=["linears", "expert banks"])
def test_an_adapter_over_matrices_served_packed_runs_saves_and_loads_beside_their_codes(tmp_path, experts):
    """An adapter over a ModelOpt W4A16 source's down projections served packed (`packed_weights`: NVFP4
    codes, its Linears' or its routed banks'), its factors bound to each packed matrix's shape
    (`quantization.matrix_geometry`) and its update added beside the packed product: its logits and its
    factors' gradients on par with the same adapter's over the codes decoded (check 1, the truth that
    model in float64); saved and loaded back, its logits bit for bit, the codes as they were; a merge, which
    would rewrite the codes, refused by name (row 19373: an adapter over a packed base was refused)."""
    from reference_error import assert_as_exact, dew_path

    from dew.lora import LoRA
    from dew.quantization import QUANTIZATION, decoded_packed

    source = _w4a16_qwen3(tmp_path / "source", experts=experts)
    packed = Pretrained.load(source, dtype="bfloat16", packed_weights=True)
    adapter = LoRA(rank=4, modules=("down_proj",)).apply(packed.model, packed.variables, key=3,
                                                         layouts=packed.layouts)
    rng = np.random.default_rng(7)
    # Its second factors moved off their zeros, so the update shows.
    variables = jax.tree_util.tree_map_with_path(
        lambda path, leaf: (leaf + rng.normal(0.0, 0.05, leaf.shape).astype(leaf.dtype)
                            if "lora_B" in jax.tree_util.keystr(path) else leaf), adapter.variables)
    assert any("lora_A" in jax.tree_util.keystr(path)
               for path, _ in jax.tree_util.tree_leaves_with_path(variables["params"]))
    dense = decoded_packed(variables)

    def run(model, tree):
        def at(tokens):
            def loss(params):
                logits = model.apply({**tree, "params": params}, tokens)
                return jnp.sum(jnp.square(logits.astype(jnp.promote_types(logits.dtype, jnp.float32))))

            grads = jax.tree_util.tree_leaves_with_path(jax.grad(loss)(tree["params"]))
            return (model.apply(tree, tokens),
                    *(leaf for path, leaf in grads if "lora_" in jax.tree_util.keystr(path)))
        return at

    def draw(seed: int):
        return (jax.random.randint(jax.random.key(seed), (2, 8), 0, 96),)

    def truth(tokens):
        with jax.enable_x64(new_val=True):
            wide = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64) if jnp.issubdtype(
                jnp.asarray(leaf).dtype, jnp.floating) else leaf, dense)
            return run(adapter.model.clone(dtype=jnp.float64), wide)(tokens)

    assert_as_exact(jax.jit(run(adapter.model, variables)), dew_path(jax.jit(run(adapter.model, dense))),
                    draw, "an adapter over matrices served packed", seeds=8, truth_fn=truth)
    adapter.save(variables, tmp_path / "adapter")
    loaded = LoRA.load(packed.model, packed.variables, tmp_path / "adapter", layouts=packed.layouts)
    tokens = draw(0)[0]
    np.testing.assert_array_equal(jax.jit(loaded.model.apply)(loaded.variables, tokens),
                                  jax.jit(adapter.model.apply)(variables, tokens))
    jax.tree.map(np.testing.assert_array_equal, dict(loaded.variables[QUANTIZATION]),
                 dict(packed.variables[QUANTIZATION]))
    with pytest.raises(ValueError):
        adapter.merge(variables)

EXPERTS = 4
@attending("reference")
def test_a_modelopt_sources_w4a16_experts_served_packed_stack_each_members_tensor_scale(tmp_path):
    """A ModelOpt source's W4A16_NVFP4 routed experts, one Linear a member each under its own tensor scale,
    loaded packed (`packed_weights`, row 11674): each projection's members stacked in their experts' order
    into one bank `[experts, in, out]` in the `QUANTIZATION` collection, no parameter beside it, its tensor
    scale `[experts]` each member's own (the gate's and the up projection's of one expert apart), its values
    exactly the ones each member's codes, block scales and tensor scale state (decoded, bitwise, against the
    stored tensors read here); the packed model's logits on par with the same model over those values
    decoded (check 1 in bf16, the truth the decoded model in float64); a load without its values holding the
    tree a load of them holds; and its export each member's own bytes."""
    from flax.traverse_util import flatten_dict
    from reference_error import assert_as_exact, dew_path

    from dew.nn.kernels.formats import NvFp4
    from dew.quantization import QUANTIZATION, decoded_packed

    source = _w4a16_qwen3(tmp_path / "source", experts=EXPERTS)
    packed, shaped = (Pretrained.load(source, dtype="bfloat16", packed_weights=True, weights=read)
                      for read in (True, False))
    banks = {path: bank for path, bank in flatten_dict(
        dict(packed.variables[QUANTIZATION]), is_leaf=lambda _, leaf: isinstance(leaf, NvFp4)).items()
        if isinstance(bank, NvFp4)}
    assert sorted(path[-2] for path in banks) == sorted(PACKED_MLP)
    assert not set(banks) & set(flatten_dict(dict(packed.variables["params"])))
    assert jax.tree.structure(shaped.variables) == jax.tree.structure(packed.variables)
    for held, shape in zip(jax.tree.leaves(packed.variables), jax.tree.leaves(shaped.variables), strict=True):
        assert (np.shape(held), np.dtype(held.dtype)) == (tuple(shape.shape), np.dtype(shape.dtype))
    stored = {name: np.asarray(value) for name, value in read_weights(source).items()}
    held = flatten_dict(dict(decoded_packed(packed.variables)["params"]))
    for path, bank in banks.items():
        stems = [f"model.layers.0.mlp.experts.{expert}.{path[-2]}.weight" for expert in range(EXPERTS)]
        np.testing.assert_array_equal(np.asarray(bank.scale), [stored[stem + "_scale_2"] for stem in stems])
        expected = []
        for stem in stems:
            codes = stored[stem]
            values = E2M1_VALUES[np.stack([codes & 15, codes >> 4], axis=-1).reshape(codes.shape[0], -1)]
            scales = np.repeat(stored[stem + "_scale"].astype(np.float32), 16, axis=-1)
            expected.append((values * scales * stored[stem + "_scale_2"]).T)
        np.testing.assert_array_equal(np.asarray(held[path], np.float32).view(np.uint32),
                                      np.stack(expected).view(np.uint32), err_msg="/".join(path))
    # Each expert's gate and up projections under tensor scales of their own.
    gate, up = (next(bank.scale for path, bank in banks.items() if path[-2] == name)
                for name in ("gate_proj", "up_proj"))
    assert not np.any(np.asarray(gate) == np.asarray(up))

    def draw(seed: int):
        return (jax.random.randint(jax.random.key(seed), (2, 8), 0, 96),)

    dense = decoded_packed(packed.variables)
    truth = _decoded_truth(packed.model, dense)

    assert_as_exact(jax.jit(lambda tokens: packed.model.apply(packed.variables, tokens)),
                    dew_path(jax.jit(lambda tokens: packed.model.apply(dense, tokens))), draw,
                    "a ModelOpt W4A16 mixture of experts served packed", seeds=EXPERT_SEEDS, truth_fn=truth)
    exported = packed.export()
    for expert in range(EXPERTS):
        for name in PACKED_MLP:
            stem = f"model.layers.0.mlp.experts.{expert}.{name}.weight"
            parts = (stem, stem + "_scale", stem + "_scale_2")
            assert_same_stored_tensors({part: np.asarray(exported[part]) for part in parts},
                                       {part: stored[part] for part in parts})


EXPERT_SEEDS = 8
"""The draws check 1 declares for the packed mixture's logits (`seeds_for`'s, sized on armada)."""


def test_an_fp8_embedding_table_decodes_its_shards_under_its_one_scale_and_writes_them_back():
    """A table an FP8 config names in `modules_to_convert` (transformers' `FP8Embedding`, Qwen4-35B-A3B-FP8's
    n-gram tables) is stored in float8_e4m3fn under one per-tensor `weight_scale`, in row shards: each shard
    decodes as transformers' module reads it (`rows.to(scale.dtype) * scale`, unscaled where it stores no
    scale), a linear of the same name ending its block format's, as transformers keeps it an FP8Linear; its
    write-back is the stored bytes (`requantize`), under a zero scale too, and a change under a zero scale,
    which no code holds, is refused. A load that serves the release's codes packs the linear alone."""
    import ml_dtypes
    import torch

    from dew.interop import codecs, quantized_loads

    rng = np.random.default_rng(15635)
    table = "model.layers.1.ple.ple_embedding.ngram_embedding"
    codes = [rng.normal(0, 40, (6, 4)).astype(ml_dtypes.float8_e4m3fn) for _ in range(3)]
    shards = {f"{table}.shard_{index}.weight": shard for index, shard in enumerate(codes)}
    # A product of a code and this scale that bfloat16 does not hold (1.125 times 1.0078125), which the
    # module rounds to the scale's dtype.
    shards[f"{table}.shard_0.weight"][0, 0] = 1.125
    linear = "model.layers.2.ple.ple_embedding.ngram_embedding"
    weight = rng.normal(0, 1, (128, 128)).astype(np.float32)
    blocks = dict(zip((f"{linear}.weight", f"{linear}.weight_scale_inv"), codecs.quantize_fp8_blocks(weight),
                      strict=True))
    config = {"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128],
                                      "activation_scheme": "dynamic",
                                      "modules_to_convert": ["ple.ple_embedding.ngram_embedding"]}}
    for scale in (np.asarray([1.0078125], ml_dtypes.bfloat16), np.asarray([0.0], ml_dtypes.bfloat16), None):
        stored = {**shards, **({} if scale is None else {f"{table}.weight_scale": scale}), **blocks}
        codec = codecs.source_quantization(config)
        assert codec is not None and set(codec.names(stored)) == {*shards, f"{linear}.weight"}
        assert set(quantized_loads.packed_banks(stored, codec, slots=None)[1]) == {f"{linear}.weight"}
        multiplier = None if scale is None else torch.from_numpy(scale.view(np.uint16)).view(torch.bfloat16)
        for name, shard in shards.items():
            rows = torch.from_numpy(shard.view(np.uint8)).view(torch.float8_e4m3fn)
            read = rows.float() if multiplier is None else (rows.to(torch.bfloat16) * multiplier).float()
            np.testing.assert_array_equal(codec.decode(stored, name), read.numpy())
        np.testing.assert_array_equal(codec.decode(stored, f"{linear}.weight"),
                                      codecs.dequantize_fp8_blocks(*blocks.values()))
        decoded = codec.dequantize(stored, names=codec.names(stored))
        kept = {part: stored[part] for name in codec.names(stored) for part in codec.grid(name)
                if part in stored}
        loaded = dict.fromkeys(codec.names(stored), "float32")
        export = codecs.source_quantization(config, grid=kept, loaded=loaded)
        written = export.requantize({name: decoded[name] for name in loaded}, tuple(loaded),
                                    {part: stored[part] for part in stored})
        assert_same_stored_tensors(written, stored)
        if scale is not None and float(scale[0]) == 0:
            changed = {name: np.ones_like(decoded[name]) for name in shards}
            # The write-back encodes each tensor as it is read (`LazyTensors`): refused at the read.
            with pytest.raises(ValueError):
                dict(export.requantize(changed, tuple(shards), {part: stored[part] for part in stored}))


@pytest.mark.parametrize("loaded", ["bfloat16", "float32"])
@pytest.mark.parametrize("powers", [False, True])
def test_an_fp8_weights_unedited_blocks_are_written_back_as_their_source_stored_them(powers, loaded):
    """One value edited in an FP8 weight of nine blocks is written back in a fresh block, and the other eight
    are the source's bytes, whatever dtype the load kept them in: a block under a zero scale among them, whose
    codes no decoded value states, or scales stored as E8M0 bytes. A load that read no values casts every
    block, its scales in the source's dtype."""
    from dew.interop import codecs
    from dew.interop.unread import Unread

    rng = np.random.default_rng(0xF8B0)
    name, parts = "w.weight", ("w.weight", "w.weight_scale_inv")
    codes, scales = codecs.quantize_fp8_blocks(rng.standard_normal((300, 260), np.float32), ue8m0=powers)
    if powers:
        scales = (scales.view(np.uint32) >> 23).astype(np.uint8)
    else:
        scales[0, 1] = 0
    source = dict(zip(parts, (codes, scales), strict=True))
    held = codecs.fp8_blocks(ue8m0=powers).decode(source, name).astype(np.dtype(loaded))
    held[270, 150] = 9  # past every other value of its block, so its scale moves too
    made = codecs.fp8_blocks(ue8m0=powers, grid=source, loaded={name: loaded}).encode(name, held)
    written, stated = (made[part] for part in parts)
    edited, block = (slice(256, 300), slice(128, 256)), (2, 1)
    same, kept = written.view(np.uint8) == codes.view(np.uint8), stated == scales
    assert not same[edited].all() and not kept[block]
    same[edited], kept[block] = True, True
    assert same.all() and kept.all() and stated.dtype == scales.dtype
    fresh = codecs.quantize_fp8_blocks(held[edited], ue8m0=powers)
    np.testing.assert_array_equal(written[edited].view(np.uint8), fresh[0].view(np.uint8))
    unread = {part: Unread(tensor.shape, tensor.dtype) for part, tensor in source.items()}
    recast = codecs.fp8_blocks(ue8m0=powers, grid=unread, loaded={name: loaded}).encode(name, held)
    assert {part: (each.shape, each.dtype) for part, each in recast.items()} == {
        part: (each.shape, each.dtype) for part, each in source.items()}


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
    from dew.quantization import coded_tables

    coded = coded_tables(live.variables, sites=("embed_tokens",))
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


@pytest.mark.parametrize("chunks", [None, 4], ids=["whole", "interleaved"])
def test_a_fused_fp8_weight_gives_each_linear_its_own_columns(chunks):
    """A weight stored fused along its outputs gives each of its Linears the columns of codes the dense load
    restores of its values, its members side by side or interleaved. A load of shapes alone does so at an
    extent no host holds, as it forms nothing of the weight's."""
    from dew.interop.quantized_loads import with_banks
    from dew.interop.streaming import WeightLayout
    from dew.interop.unread import Unread
    from dew.nn.kernels.formats import Fp8Bank
    from dew.quantization import QUANTIZATION

    def bound(bank, depth, widths):
        names = [f"proj_{at}" for at in range(len(widths))]
        layout = WeightLayout("fused.weight", tuple(("params", name, "kernel") for name in names),
                              (sum(widths), depth), transpose=(1, 0), concatenate=-1, chunks=chunks)
        leaves = {name: {"kernel": Unread((depth, width), np.float32)}
                  for name, width in zip(names, widths, strict=True)}
        held = with_banks({"params": leaves}, (layout,), {"fused.weight": bank})[QUANTIZATION]
        return layout, [held[name]["kernel"] for name in names]

    rng, widths = np.random.default_rng(0xF5ED), (64, 32, 96)
    bank = Fp8Bank(rng.integers(-8, 9, (192, 256)).astype(jnp.float8_e4m3fn),
                   rng.uniform(1, 2, (2, 192)).astype(np.float32))
    layout, members = bound(bank, 256, widths)
    restored = layout.restored(np.asarray(bank.decoded()).T, [(256, width) for width in widths])
    for member, kernel in zip(members, restored, strict=True):
        np.testing.assert_array_equal(member.decoded(), kernel)
    shape, extent = jax.ShapeDtypeStruct, 1 << 20
    unread = Fp8Bank(shape((extent, extent), jnp.float8_e4m3fn), shape((extent // 128, extent), jnp.float32))
    _, members = bound(unread, extent, (extent // 2, extent // 2))
    assert [member.shape for member in members] == [(extent, extent // 2)] * 2


def test_a_layers_routed_mxfp8_experts_load_packed_as_the_planes_the_source_stores():
    """A source of FP8 blocks of 32 inputs under powers of two: each layer's routed experts, served packed,
    are one `MxFp8Bank` whose planes are the stored codes and the scales' exponent bytes, stored raw, E8M0 or
    float32, exactly the values the source decodes to. An attention projection, and an expert under a scale
    that is no power of two, stay dense, as a load of shapes alone tells of the first."""
    from dew.interop.codecs import fp8_blocks
    from dew.interop.hf_decoders import DecoderBinding, expert_slots, family_entry, translate_config
    from dew.interop.quantized_loads import packed_banks, with_banks
    from dew.interop.streaming import WeightLayout
    from dew.interop.unread import Sliced, Unread
    from dew.nn.kernels.formats import MxFp8Bank
    from dew.quantization import QUANTIZATION, PackedDecode

    class ExpertRows(PackedDecode):
        def __array__(self, dtype=None, copy=None):
            raise AssertionError("an export of one expert decoded the whole bank")

    rng = np.random.default_rng(823)
    codec = fp8_blocks((1, 32), ue8m0=True)
    config = json.loads((CODECS.parent / "hf/qwen3-moe-tiny/config.json").read_text())
    record = translate_config(config)
    slots = expert_slots(DecoderBinding(family_entry(config["model_type"]), record))
    experts = tuple(f"model.layers.0.mlp.experts.{expert}.up_proj.weight" for expert in range(3))
    attention, path = "model.layers.3.self_attn.q_proj.weight", ("mlp", "experts", "up_proj", "kernel")
    exponents = {name: rng.integers(120, 134, (64, 3)).astype(np.uint8) for name in (*experts, attention)}
    codes = {name: rng.integers(-8, 9, (64, 96)).astype(jnp.float8_e4m3fn) for name in exponents}
    layouts = tuple(WeightLayout(name, (("params", *path),), (64, 96), transpose=(1, 0), expert_index=expert)
                    for expert, name in enumerate(experts))
    for stated in (lambda held: held, lambda held: held.view(jnp.float8_e8m0fnu),
                   lambda held: held.view(jnp.float8_e8m0fnu).astype(np.float32)):
        stored = {**codes, **{f"{name}_scale_inv": stated(held) for name, held in exponents.items()}}
        rest, banks, compared = packed_banks(stored, codec, slots=slots)
        assert set(banks) == set(compared) == set(experts)
        assert {attention, f"{attention}_scale_inv"} <= set(rest)
        leaf = {"mlp": {"experts": {"up_proj": {"kernel": np.zeros((3, 96, 64), np.float32)}}}}
        bound = with_banks({"params": leaf}, layouts, banks)[QUANTIZATION]
        bank = bound["mlp"]["experts"]["up_proj"]["kernel"]
        assert isinstance(bank.checked(), MxFp8Bank)
        np.testing.assert_array_equal(np.asarray(bank.scales).view(np.uint8),
                                      np.stack([exponents[name] for name in experts]))
        np.testing.assert_array_equal(np.asarray(bank.decoded(jnp.float32)),
                                      np.stack([codec.decode(stored, name).T for name in experts]))
        packed = {"params": {"mlp": {"experts": {"up_proj": {"kernel": ExpertRows(bank, [])}}}}}
        for name, layout in zip(experts, layouts, strict=True):
            np.testing.assert_array_equal(layout.export(packed), codec.decode(stored, name))
            read = compared[name]
            assert isinstance(read, Sliced)
            np.testing.assert_array_equal(read.rows(5, 9), codec.decode(stored, name)[5:9])
        shapes = {name: Unread(held.shape, held.dtype) for name, held in stored.items()}
        _, abstract, _ = packed_banks(shapes, codec, slots=slots)
        assert {name: bank.shape for name, bank in abstract.items()} == dict.fromkeys(experts, (96, 64))
    # The same bank can mix quantized members with an ordinary matrix or a
    # block scaled by a non-power of two. A partial stack must decode whole.
    for plain in (False, True):
        uneven = {**stored, f"{experts[0]}_scale_inv": np.full((64, 3), 3, np.float32)}
        if plain:
            del uneven[f"{experts[0]}_scale_inv"]
            uneven[experts[0]] = codes[experts[0]].astype(np.float32)
        rest, banks, compared = packed_banks(uneven, codec, slots=slots)
        assert not banks and not compared
        for name, tensor in uneven.items():
            np.testing.assert_array_equal(rest[name], tensor)
    # Wrapper spellings still refer to one decoder projection. One dense
    # member leaves the mixed stack whole in both the headers and the load.
    from dew.interop.hf_decoders import translate_wrapper_config

    wrapper = json.loads((CODECS.parent / "hf/qwen35-tiny-mm/config.json").read_text())
    text = translate_wrapper_config(wrapper)
    wrapped_slots = expert_slots({**text, "text": record, "text_model_type": config["model_type"]})
    def spelling(name):
        return ("model." if experts[0] in name else "") + "language_model." + name

    for members, expected in ((stored, set(map(spelling, experts))), (uneven, set())):
        wrapped = {spelling(name): tensor for name, tensor in members.items()}
        for source in (wrapped, {name: Unread(x.shape, x.dtype) for name, x in wrapped.items()}):
            _, banks, compared = packed_banks(source, codec, slots=wrapped_slots)
            assert set(banks) == set(compared) == expected
    zero_codes = np.array(codes[experts[0]], copy=True)
    zero_codes[0, :32] = jnp.float8_e4m3fn(0.0)
    zero_scales = exponents[experts[0]].view(jnp.float8_e8m0fnu).astype(np.float32).copy()
    zero_scales[0, 0] = 0.0
    zero_stored = {**stored, experts[0]: zero_codes, f"{experts[0]}_scale_inv": zero_scales}
    _, zero_banks, _ = packed_banks(zero_stored, codec, slots=slots)
    assert set(zero_banks) == set(experts)
    np.testing.assert_array_equal(np.asarray(zero_banks[experts[0]].decoded(jnp.float32)),
                                  codec.decode(zero_stored, experts[0]).T)


@pytest.mark.parametrize("scale", [np.full((2, 1), 127, np.uint8), np.ones((2, 1), jnp.float8_e8m0fnu),
                                   np.ones((2, 1), np.float32), np.ones((2, 1), jnp.bfloat16)],
                         ids=["raw byte", "E8M0", "float32", "bfloat16"])
def test_a_unit_code_under_a_unit_scale_is_one_loaded_dense_or_packed(scale):
    """An FP8 block's scale is one value however its source stores it: a unit code under exponent byte 127,
    raw or typed E8M0, or under the float it states, is one to a load that decodes it and to one that serves
    it packed. An integer that states no exponent is refused by both."""
    from dew.interop.codecs import PackedWeight, source_quantization
    from dew.interop.quantized_weights import stored_grid, weight_records

    config = {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [1, 32],
                                      "scale_fmt": "ue8m0"}}
    codec, name = source_quantization(config), "model.layers.0.mlp.experts.0.up_proj.weight"
    assert codec is not None
    stored = {name: np.ones((2, 32), jnp.float8_e4m3fn), f"{name}_scale_inv": scale}
    packed = codec.as_packed(stored, name)
    assert isinstance(packed, PackedWeight)
    np.testing.assert_array_equal(codec.decode(stored, name), np.ones((2, 32), np.float32))
    served = packed.bank().decoded(jnp.float32)
    np.testing.assert_array_equal(np.asarray(served), np.ones((32, 2), np.float32))
    records = weight_records(codec, stored, (name,), None)
    writer = source_quantization(config, grid=stored_grid(records), loaded={name: None})
    assert writer is not None
    specs = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), stored)
    values = np.asarray(served).T.copy()
    for edited in (False, True):
        if edited:
            values[1] = 1024.0
        written = writer.requantize({name: values}, (name,), specs)
        for part, tensor in stored.items():
            reread = written[part]
            assert reread.dtype == tensor.dtype
            kept = slice(None, 1 if edited else 2)
            np.testing.assert_array_equal(reread[kept].view(np.uint8), tensor[kept].view(np.uint8))
        np.testing.assert_array_equal(codec.decode(written, name), values)
    signed = {**stored, f"{name}_scale_inv": np.full((2, 1), 127, np.int32)}
    for read in (codec.decode, codec.as_packed):
        with pytest.raises(ValueError):
            read(signed, name)


def test_a_packed_mxfp8_bank_exports_every_code_its_source_stores():
    """Each of E4M3's 256 codes under E8M0's least bytes, whose products lie below bfloat16's subnormals and
    float32's normals, under a middle one, one near float32's largest and the NaN byte: a bank served packed
    reaches the export (`quantization.deferred_packed`) as its source's own decode, bit for bit, so every code
    is written back as it was read."""
    from dew.interop.codecs import PackedWeight, inkling2_experts
    from dew.quantization import QUANTIZATION, deferred_packed

    exponents = np.asarray([0, 1, 9, 127, 246, 255], np.uint8)
    codes = np.tile(np.arange(256, dtype=np.uint8).reshape(1, 8, 32), (len(exponents), 1, 1))
    name = "model.layers.0.mlp.experts.w2_weight"
    stored = {name: codes.view(jnp.float8_e4m3fn),
              f"{name}_scale": np.repeat(exponents[:, None, None], 8, axis=1)}
    packed = inkling2_experts().as_packed(stored, name)
    assert isinstance(packed, PackedWeight)
    bank = packed.bank()
    held = deferred_packed({QUANTIZATION: {"experts": {"kernel": bank}}})["params"]["experts"]["kernel"]
    weight = np.asarray(held).swapaxes(-1, -2)
    np.testing.assert_array_equal(weight.view(np.uint32),
                                  np.asarray(inkling2_experts().decode(stored, name)).view(np.uint32))
    written = inkling2_experts(grid=stored, loaded={name: None}).encode(name, weight)
    assert set(written) == set(stored)
    for part, tensor in stored.items():
        np.testing.assert_array_equal(written[part].view(np.uint8), tensor.view(np.uint8), err_msg=part)
