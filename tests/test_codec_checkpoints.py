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


E2M1_VALUES = np.asarray([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
"""Each E2M1 code's value, its sign bit 3, code 8 read as +0 (ModelOpt's reader's)."""

PACKED_MLP = ("gate_proj", "up_proj", "down_proj")
"""The Linears `_w4a16_qwen3` stores as ModelOpt W4A16_NVFP4."""

PACKED_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
"""The attention's Linears `_w4a16_qwen3` stores as W4A16_NVFP4 too where asked, beside their biases."""


def _w4a16_qwen3(directory: Path, attention: bool = False, untied: float | None = None,
                 activations: bool = False, *, experts: int = 0) -> Path:
    """Qwen3 with packed MLP weights, optionally packed attention and head.
    When activations are quantized, store a separate scale for every linear input."""
    import ml_dtypes
    from safetensors.numpy import save_file

    width, inner, heads, kv, head = 256, 256, 4, 2, 64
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
    with pytest.raises(ValueError, match="packed .*which a merge would rewrite"):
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
    which no code holds, is refused."""
    import ml_dtypes
    import torch

    from dew.interop import codecs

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
                                      "modules_to_convert": ["ple.ple_embedding.ngram_embedding"]}}
    for scale in (np.asarray([1.0078125], ml_dtypes.bfloat16), np.asarray([0.0], ml_dtypes.bfloat16), None):
        stored = {**shards, **({} if scale is None else {f"{table}.weight_scale": scale}), **blocks}
        codec = codecs.source_quantization(config)
        assert codec is not None and set(codec.names(stored)) == {*shards, f"{linear}.weight"}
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
        written = export.requantize({name: decoded[name] for name in shards}, tuple(shards),
                                    {part: stored[part] for part in stored})
        assert_same_stored_tensors(written, {name: stored[name] for name in written})
        if scale is not None and float(scale[0]) == 0:
            changed = {name: np.ones_like(decoded[name]) for name in shards}
            # The write-back encodes each tensor as it is read (`LazyTensors`): refused at the read.
            with pytest.raises(ValueError):
                dict(export.requantize(changed, tuple(shards), {part: stored[part] for part in stored}))
