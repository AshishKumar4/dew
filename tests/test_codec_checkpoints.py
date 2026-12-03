"""Every quantized checkpoint fixture through Dew's public load and save.

Each one computes its format's own reference forward over the same files,
saves back to the bytes it was read from, and reloads to the same logits:
ModelOpt's NVFP4 and its per-layer FP8 and NVFP4 table, compressed-tensors'
NVFP4 with input QDQ under either local-scale rounding, and weight-only FP8
and NVFP4 storage. The weight readers, activation quantizers and gradients
the forwards compose are each format's own file's: tests/test_modelopt_nvfp4.py,
tests/test_modelopt_mixed.py, tests/test_nvfp4_qdq.py and
tests/test_nvfp4_storage.py.
"""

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
CHECKPOINTS = ("modelopt/tiny", "modelopt/mixed", *(f"nvfp4_qdq/{kind}" for kind in NVFP4_QDQ_CASES),
               "storage/fp8", "storage/nvfp4")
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


def pipeline_arms(name: str):
    """tools/venv_reference.py's site of checkpoint `name`: its recording, draw, Dew run and leaf."""
    return CODECS / name / "recording.npz", drawing(name), computing(name), ("logits",)


@attending("reference")
@pytest.mark.parametrize("name", RECORDED)
def test_a_quantized_checkpoint_computes_its_reference(name):
    """The reference is the format author's own CPU forward of the same files, and Dew's logits are on par
    with it over drawn ids (check 1). Float64 widens the weights the author's reader decodes exactly
    (weight-only NVFP4 rounds them to bf16, FP8 to its stored scale's dtype), so the format's quantization is
    common to both forwards and the check measures only their rounding."""
    assert_arms_as_recorded(pipeline_arms(name), site(name), CODEC_SEEDS[name], f"{name} logits")


@attending("reference")
@pytest.mark.parametrize("name", CHECKPOINTS)
def test_a_quantized_checkpoint_saves_its_own_bytes(name, tmp_path):
    """The checkpoint held in its own storage (`param_dtype='auto'`) saves its own bytes; held in float32
    masters it saves each dense weight the source stored narrower at the masters' width, the same values,
    and every other tensor's bytes. Both reload to the same logits."""
    directory = CODECS / name
    with np.load(directory / "reference.npz") as reference:
        ids = reference["ids"].astype(np.int32)
    loaded = Pretrained.load(directory, dtype="float32")
    actual = np.asarray(loaded.model.apply(loaded.variables, ids))
    stored = read_weights(directory)
    own = tmp_path / "own"
    Pretrained.load(directory, dtype="float32", param_dtype="auto").save(own)
    assert_same_stored_tensors(read_weights(own), stored)
    masters = tmp_path / "masters"
    loaded.save(masters)
    written = read_weights(masters)
    assert set(written) == set(stored)
    for tensor, value in stored.items():
        if written[tensor].dtype == value.dtype:
            assert_same_stored_tensors({tensor: written[tensor]}, {tensor: value})
        else:
            assert jnp.issubdtype(value.dtype, jnp.floating) and written[tensor].dtype == np.float32, tensor
            np.testing.assert_array_equal(written[tensor], value.astype(np.float32), err_msg=tensor)
    for saved in (own, masters):
        reloaded = Pretrained.load(saved, dtype="float32")
        np.testing.assert_array_equal(reloaded.model.apply(reloaded.variables, ids), actual)


E2M1_VALUES = np.asarray([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
"""Each E2M1 code's value, its sign bit 3, code 8 read as +0 (ModelOpt's reader's)."""

PACKED_MLP = ("gate_proj", "up_proj", "down_proj")
"""The Linears `_w4a16_qwen3` stores as ModelOpt W4A16_NVFP4."""

PACKED_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
"""The attention's Linears `_w4a16_qwen3` stores as W4A16_NVFP4 too where asked, beside their biases."""


def _w4a16_qwen3(directory: Path, attention: bool = False, untied: float | None = None,
                 activations: bool = False) -> Path:
    """A one-layer Qwen3 whose MLP's Linears ModelOpt stores as W4A16_NVFP4 (`quant_algo`, the layers whose
    scales are stored): U8 pairs of drawn codes, drawn E4M3 block scales and a float32 global scale, each
    depth one NVFP4 stage (256, `formats.NVFP4_STAGE`); its attention bf16, or with `attention` W4A16 too
    and biased (`attention_bias`, Qwen2's), its norms and embedding bf16, the embedding its tied head, or
    with `untied` an output head of its own stored W4A16 under that tensor scale. With `activations` they
    are W4A4 (`NVFP4`), each beside a drawn float32 input scale its input quantizes under."""
    import ml_dtypes
    from safetensors.numpy import save_file

    width, inner, heads, kv, head = 256, 256, 4, 2, 64
    rng = np.random.default_rng(0x8550)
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
    packed = {f"mlp.{name}": shape for name, shape in zip(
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
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config))
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    return directory


W4A4_SEEDS = 8
"""The draws check 1 declares for a W4A4 source's packed logits (`seeds_for`'s, sized on armada)."""


@attending("reference")
def test_a_modelopt_sources_w4a4_linears_served_packed_quantize_their_inputs_as_decoded_ones_do(tmp_path):
    """A ModelOpt source's W4A4 NVFP4 Linears (`NVFP4`: each weight's codes under its block and tensor
    scales, its input quantized and dequantized under a stored input scale) loaded packed at bfloat16
    (row 11674): each kernel an NVFP4 matrix in `QUANTIZATION`, its input scale beside it as the decoded
    load holds it, and the packed model's logits on par with the decoded load's, which quantizes its
    inputs alike and multiplies its decoded weights (check 1, the truth that load in float64, its input
    quantization's scale arithmetic the fp32 its format states and run as given, every product float64,
    sized at 8 on armada); its logits moved by a site's input scale (its packed products read the quantized
    rows); a packed load
    at another dtype, whose product would round its quantized rows again, is refused."""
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

    wide = decoded.model.clone(dtype="float64")

    @as_given
    def truth(tokens):
        # The source's input QDQ computes its scales in fp32 by its format (`quantization.nvfp4_input_qdq`):
        # a stated rounding, which the gate reads only as casts; every other operation float64.
        with jax.enable_x64(new_val=True):
            variables = jax.tree.map(lambda leaf: np.asarray(leaf, np.float64) if np.issubdtype(
                np.asarray(leaf).dtype, np.floating) else np.asarray(leaf), decoded.variables)
            return np.asarray(jax.jit(wide.apply)(variables, np.asarray(tokens)))

    served = jax.jit(packed.model.apply)
    assert_as_exact(lambda tokens: served(packed.variables, tokens),
                    jax.jit(lambda tokens: decoded.model.apply(decoded.variables, tokens)), draw,
                    "a ModelOpt W4A4 model served packed", seeds=W4A4_SEEDS, truth_fn=truth)
    # A power of two moves no product: E4M3 local scales take it exactly. 1.37 moves their rounding.
    moved = {path: (leaf * np.float32(1.37) if path[-1] == INPUT_SCALES["nvfp4"] and path[-2] == "down_proj"
                    else leaf) for path, leaf in held.items()}
    rescaled = {**packed.variables, QUANTIZATION: unflatten_dict(moved)}
    tokens, = draw(0)
    assert not np.array_equal(np.asarray(served(rescaled, tokens)),
                              np.asarray(served(packed.variables, tokens)))
    with pytest.raises(ValueError):
        Pretrained.load(source, dtype="float32", packed_weights=True)


@attending("reference")
def test_a_modelopt_sources_w4a16_linears_served_packed_are_on_par_with_them_decoded(tmp_path):
    """A ModelOpt source's W4A16_NVFP4 Linears loaded packed (`Pretrained.load`'s `packed_weights`, row
    8550): each kernel an NVFP4 matrix in the `QUANTIZATION` collection, no parameter beside it, holding
    exactly the values its codes, block scales and global scale state (decoded, bitwise, against the
    stored tensors read here); the packed model's logits on par with the same model over those values
    decoded (check 1 in bf16, the truth the decoded model in float64); and its export the source's own
    bytes."""
    from flax.traverse_util import flatten_dict
    from reference_error import assert_as_exact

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
                    jax.jit(lambda tokens: packed.model.apply(dense, tokens)), draw,
                    "a ModelOpt W4A16 model served packed", seeds=8, truth_fn=truth)
    exported = packed.export()
    for name in PACKED_MLP:
        stem = f"model.layers.0.mlp.{name}.weight"
        parts = (stem, stem + "_scale", stem + "_scale_2")
        assert_same_stored_tensors({part: np.asarray(exported[part]) for part in parts},
                                   {part: stored[part] for part in parts})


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


EXPERTS = 4
"""The routed experts of `_w4a16_qwen3_moe`'s one sparse layer."""


def _w4a16_qwen3_moe(directory: Path) -> Path:
    """A one-layer Qwen3-MoE whose routed experts ModelOpt stores as W4A16_NVFP4, one Linear a member
    (`mlp.experts.<k>.<projection>.weight`): U8 pairs of drawn codes, drawn E4M3 block scales and a float32
    global scale each member's own, every depth one NVFP4 stage (256); its router, attention, norms and
    embedding bf16, the embedding its tied head."""
    import ml_dtypes
    from safetensors.numpy import save_file

    width, inner, heads, kv, head = 256, 256, 4, 2, 64
    rng = np.random.default_rng(0x11674)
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
               layer + "self_attn.o_proj.weight": dense(width, heads * head),
               layer + "mlp.gate.weight": dense(EXPERTS, width)}
    for expert in range(EXPERTS):
        for name, (outputs, inputs) in zip(PACKED_MLP, ((inner, width), (inner, width), (width, inner)),
                                           strict=True):
            stem = f"{layer}mlp.experts.{expert}.{name}.weight"
            tensors[stem] = rng.integers(0, 256, (outputs, inputs // 2)).astype(np.uint8)
            tensors[stem + "_scale"] = rng.uniform(0.25, 4, (outputs, inputs // 16)).astype(
                ml_dtypes.float8_e4m3fn)
            tensors[stem + "_scale_2"] = np.asarray(rng.uniform(0.002, 0.02), np.float32)
    config = {"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_size": width,
              "intermediate_size": inner, "moe_intermediate_size": inner, "num_hidden_layers": 1,
              "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": head, "hidden_act": "silu",
              "vocab_size": 96, "max_position_embeddings": 64, "rms_norm_eps": 1e-6,
              "tie_word_embeddings": True,
              "attention_bias": False, "num_experts": EXPERTS, "num_local_experts": EXPERTS,
              "num_experts_per_tok": 2, "decoder_sparse_step": 1, "mlp_only_layers": [],
              "norm_topk_prob": True, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
              "dtype": "bfloat16",
              "quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4",
                                      "producer": {"name": "modelopt", "version": "0.47.0"}}}
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config))
    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    return directory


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
    from reference_error import assert_as_exact

    from dew.nn.kernels.formats import NvFp4
    from dew.quantization import QUANTIZATION, decoded_packed

    source = _w4a16_qwen3_moe(tmp_path / "source")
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
                    jax.jit(lambda tokens: packed.model.apply(dense, tokens)), draw,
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


@attending("reference")
def test_a_modelopt_w4a16_load_without_its_values_holds_the_packed_tree_and_refuses_an_adapter(tmp_path):
    """A ModelOpt W4A16 source with its biased attention packed too (Qwen2's `attention_bias`, row 8550's
    review): its load without values (`weights=False`, a resume's) holds the tree a load of its values holds,
    every packed kernel's leaves at their shapes and dtypes; served, its attention's projections pack into
    no group (each member's kernel is packed, its bias a parameter), its logits finite; and an adapter over
    a packed kernel is refused by name, a biased one's and an unbiased one's, whose layer holds no
    parameter at all."""
    from dew.lora import LoRA
    from dew.nn.projections import projection_groups

    source = _w4a16_qwen3(tmp_path / "source", attention=True)
    packed, shaped = (Pretrained.load(source, dtype="bfloat16",
                                      packed_weights=True, weights=read) for read in (True, False))
    assert jax.tree.structure(shaped.variables) == jax.tree.structure(packed.variables)
    for held, shape in zip(jax.tree.leaves(packed.variables), jax.tree.leaves(shaped.variables), strict=True):
        assert (np.shape(held), np.dtype(held.dtype)) == (tuple(shape.shape), np.dtype(shape.dtype))
    assert projection_groups(packed.model, packed.variables) == ()
    ids = jnp.asarray(np.random.default_rng(3).integers(0, 96, (2, 8)), jnp.int32)
    assert np.isfinite(np.asarray(packed.model.apply(packed.variables, ids), np.float32)).all()
    for module in ("q_proj", "gate_proj"):
        with pytest.raises(ValueError):
            packed.adapt(LoRA(rank=2, modules=(module,)), key=0)


WITNESSES = {2.0 ** -124: {}, 2.0 ** -126 * (1 + 7 * 2.0 ** -23): {(0, 0): 0x00300003},
             2.0 ** 119: {(0, 16): 0x7F800000}, 2.0 ** 122: {(0, 16): 0x7F800000, (0, 18): 0x7F800000}}
"""A packed head's tensor scales, each with the values whose bits it fixes (`_w4a16_qwen3`'s planted ones):
1.5 times 0.25 near the least normal, once rounded (twice, `0x00300002`); 6 times 128 times 2^119, 1.5 2^128,
and 1 times 128 times 2^122, 2^129, infinities (row 11740's review: a NaN and 2^127)."""


@attending("reference")
@pytest.mark.parametrize("overall", list(WITNESSES), ids=["a power of two", "near the least normal",
                                                         "past the largest", "its factor past it"])
def test_a_packed_output_heads_vocabulary_rows_are_its_decoded_values(tmp_path, overall):
    """A ModelOpt source whose untied output head is stored W4A16, served packed (`packed_weights`): the
    rows a reader of the vocabulary takes from its head (`vocabulary_rows`, a joint schema head's draw and
    readout among them) are the head's values its stored codes, block scales and tensor scale state, each
    product rounded once, as the same model over its banks decoded gives them, no dense head held beside the
    packed one (row 11740). Under its tensor scale (`overall`) its planted values' bits are `WITNESSES`':
    float32 subnormals, which XLA's CPU multiply would flush, a product rounded twice would miss, and
    infinities past the largest finite (row 11740's review)."""
    from dew.quantization import QUANTIZATION, decoded_packed

    source = _w4a16_qwen3(tmp_path / "source", untied=overall)
    loaded = Pretrained.load(source, dtype="float32", packed_weights=True)
    assert "lm_head" in loaded.variables[QUANTIZATION] and "lm_head" not in loaded.variables["params"]
    stored = {name: np.asarray(value) for name, value in read_weights(source).items()}
    codes = stored["lm_head.weight"]
    values = E2M1_VALUES[np.stack([codes & 15, codes >> 4], axis=-1).reshape(codes.shape[0], -1)]
    scales = np.repeat(stored["lm_head.weight_scale"].astype(np.float32), 16, axis=-1)
    # Each code times its block's scale is exact in float32, and numpy's multiply by the tensor scale rounds
    # it once, a subnormal kept, an overflow an infinity.
    with np.errstate(over="ignore"):
        expected = values * scales * stored["lm_head.weight_scale_2"]
    for where, bits in WITNESSES[overall].items():
        assert expected.view(np.uint32)[where] == bits
    tiny = np.finfo(np.float32).tiny
    assert overall > 1 or np.any((expected != 0) & (np.abs(expected) < tiny))
    rows = type(loaded.model).vocabulary_rows
    for variables in (loaded.variables, decoded_packed(loaded.variables)):
        np.testing.assert_array_equal(np.asarray(loaded.model.apply(variables, method=rows)).view(np.uint32),
                                      expected.view(np.uint32))


def test_a_packed_matrixs_non_finite_products_are_ieees():
    """A packed matrix's values under a non-finite tensor scale, each product IEEE's (`packed_values`): an
    infinite scale times a zero code a NaN, times any other an infinity of their sign, a NaN scale's values
    NaNs; and the classification read off the operands' bits where a float32 multiply would flush a
    subnormal first (XLA's CPU, row 11795): a bfloat16 `0x0001` times -inf is -inf, +inf times float32
    `0x00000001` is +inf, in either order of finite and infinite."""
    from dew.nn.float_bits import owed_product
    from dew.nn.kernels.formats import NvFp4
    from dew.quantization import packed_values

    codes = np.zeros((256, 2), np.float32)
    codes[1, 0], codes[2, 0] = 1.5, -6.0
    ones = np.ones((16, 2), np.float32).astype(jnp.float8_e4m3fn)
    values = np.asarray(packed_values(NvFp4.of(codes, ones, -np.inf)))
    assert np.isnan(values[0, 0]) and values[1, 0] == -np.inf and values[2, 0] == np.inf
    assert np.isnan(np.asarray(packed_values(NvFp4.of(codes, ones, np.nan)))).all()
    tiny = np.uint32(1).view(np.float32)
    subnormal = jax.lax.bitcast_convert_type(jnp.asarray([1], jnp.uint16), jnp.bfloat16)
    infinite = jnp.asarray([np.inf], jnp.bfloat16)
    for value, scale, expected in ((subnormal, -np.inf, 0xFF800000), (infinite, tiny, 0x7F800000)):
        got = owed_product(value, jnp.asarray(scale, jnp.float32), 8)
        assert np.asarray(got).view(np.uint32)[0] == expected

