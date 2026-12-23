"""GGUF files read as the HF config and tensors transformers reads from them.

The offline cases write tiny GGUF files with gguf-py's own writer, in the
layout llama.cpp's converter produces: Llama's q_proj and k_proj rows in
llama.cpp's rotary order (convert_hf_to_gguf.py `LlamaModel.permute`,
restated in `permute` below), every other tensor as HF stores it
transposed into GGUF's reversed shape. The reference is transformers 5.16.1
reading the same file (`AutoModelForCausalLM.from_pretrained(..., gguf_file=)`);
both sides dequantize the same bytes with gguf-py, so tensors agree exactly.

The network case reads bartowski's SmolLM2-135M-Instruct GGUF files at a
pinned commit against transformers over the same file.
"""


import gguf
import numpy as np

HIDDEN, HEADS, KV_HEADS, FFN, LAYERS, VOCAB = 256, 4, 2, 256, 2, 256
"""Every matrix's row is 256 values wide, one K-quant super-block."""


def permute(weight: np.ndarray, heads: int) -> np.ndarray:
    """llama.cpp's converter reordering HF q_proj/k_proj rows (`LlamaModel.permute`)."""
    return (weight.reshape(heads, 2, weight.shape[0] // heads // 2, *weight.shape[1:])
            .swapaxes(1, 2).reshape(weight.shape))


def head_dim(architecture: str) -> int:
    """Qwen3Config's head_dim, which transformers' GGUF table never reads, is 128."""
    return 128 if architecture == "qwen3" else HIDDEN // HEADS


def hf_tensors(architecture: str, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """A random HF checkpoint of the tiny decoder, tied head, in [out, in] layout."""
    width = head_dim(architecture)
    shapes = {"model.embed_tokens.weight": (VOCAB, HIDDEN), "model.norm.weight": (HIDDEN,)}
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}."
        shapes |= {prefix + "self_attn.q_proj.weight": (HEADS * width, HIDDEN),
                   prefix + "self_attn.k_proj.weight": (KV_HEADS * width, HIDDEN),
                   prefix + "self_attn.v_proj.weight": (KV_HEADS * width, HIDDEN),
                   prefix + "self_attn.o_proj.weight": (HIDDEN, HEADS * width),
                   prefix + "mlp.gate_proj.weight": (FFN, HIDDEN),
                   prefix + "mlp.up_proj.weight": (FFN, HIDDEN),
                   prefix + "mlp.down_proj.weight": (HIDDEN, FFN),
                   prefix + "input_layernorm.weight": (HIDDEN,),
                   prefix + "post_attention_layernorm.weight": (HIDDEN,)}
        if architecture == "qwen2":
            shapes |= {prefix + f"self_attn.{name}.bias": (rows,) for name, rows in
                       (("q_proj", HEADS * width), ("k_proj", KV_HEADS * width),
                        ("v_proj", KV_HEADS * width))}
        if architecture == "qwen3":
            shapes |= {prefix + "self_attn.q_norm.weight": (width,),
                       prefix + "self_attn.k_norm.weight": (width,)}
    return {name: (rng.standard_normal(shape) * (0.05 if len(shape) == 2 else 1.0)
                   + (1.0 if name.endswith("norm.weight") else 0.0)).astype(np.float32)
            for name, shape in shapes.items()}


GGUF_NAMES = {"model.embed_tokens": "token_embd", "model.norm": "output_norm",
              "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
              "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
              "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
              "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
              "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm"}
"""llama.cpp's names, written out here as the file's author sees them."""


def gguf_name(hf_name: str) -> str:
    stem, _, suffix = hf_name.rpartition(".")
    if stem.startswith("model.layers."):
        layer, _, module = stem.removeprefix("model.layers.").partition(".")
        return f"blk.{layer}.{GGUF_NAMES[module]}.{suffix}"
    return f"{GGUF_NAMES[stem]}.{suffix}"


def q4_k(rows: int, columns: int, rng: np.random.Generator) -> np.ndarray:
    """Random Q4_K super-blocks: fp16 d and dmin, 12 packed scale bytes, 128 nibble bytes.

    gguf-py cannot quantize to Q4_K, so the bytes are drawn directly with
    small finite fp16 scales; any byte pattern is a valid Q4_K block.
    """
    blocks = rows * columns // 256
    scales = (rng.uniform(1e-3, 2e-3, (blocks, 2)).astype(np.float16)).view(np.uint8)
    rest = rng.integers(0, 256, (blocks, 140), dtype=np.uint8)
    return np.concatenate([scales, rest], axis=1).reshape(rows, columns // 256 * 144)


def byte_tokens() -> list[str]:
    """GPT-2's byte-level alphabet, one token per byte, with the last two bytes'
    slots given to the two merges' products, so any text without them encodes.
    Two, because a one-element GGUF array reads back as a scalar."""
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    return [bytes_to_unicode()[index] for index in range(VOCAB - 2)] + ["lo", "llo"]


def write_byte_vocabulary(writer) -> None:
    """The byte-level BPE vocabulary every non-Gemma file here carries (`byte_tokens`), its two
    merges and its special ids."""
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(byte_tokens())
    writer.add_token_types([1] * VOCAB)
    writer.add_token_merges(["l o", "l lo"])
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(1)

def stacked_experts(rng: np.random.Generator, *, shared: bool) -> dict[str, np.ndarray]:
    """Two experts' projections a layer, as llama.cpp stacks them under its own names; where a family has a
    `shared` expert (Qwen2-MoE), its gate's one row flat, as older converters stored it."""
    drawn = {}
    for layer in range(LAYERS):
        for name in ("gate", "up", "down"):
            stacked = rng.normal(size=(2, FFN, HIDDEN)).astype(np.float32)
            drawn[f"blk.{layer}.ffn_{name}_exps.weight"] = stacked
        if shared:
            drawn[f"blk.{layer}.ffn_gate_inp_shexp.weight"] = rng.normal(size=HIDDEN).astype(np.float32)
    return drawn


def write_gguf(
    path,
    architecture: str,
    qtype,
    tensors: dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    extra: tuple[str, ...] = (),
    scaling: float | None = None,
    experts: dict[str, np.ndarray] | None = None,
    alignment: int | None = None,
    raw: dict[str, np.ndarray] | None = None,
) -> None:
    """Write `tensors` as llama.cpp would: metadata, a byte-level BPE vocabulary, and
    every matrix in `qtype` (norms and biases stay F32, as llama.cpp keeps them), and an MoE
    file's `experts` (`stacked_experts`); each tensor at a multiple of `alignment` bytes where given, and
    `raw` tensors' bytes as they are, stated as `qtype`."""
    writer = gguf.GGUFWriter(str(path), architecture)
    if alignment is not None:
        writer.add_custom_alignment(alignment)
    writer.add_block_count(LAYERS)
    writer.add_context_length(128)
    writer.add_embedding_length(HIDDEN)
    writer.add_feed_forward_length(FFN)
    writer.add_head_count(HEADS)
    writer.add_head_count_kv(KV_HEADS)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_rope_freq_base(10000.0)
    writer.add_vocab_size(VOCAB)
    if scaling is not None:
        writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
        writer.add_rope_scaling_factor(scaling)
    if experts:
        writer.add_expert_count(2)
        for name, value in experts.items():
            stored = value if value.ndim == 1 else gguf.quants.quantize(value, qtype)
            writer.add_tensor(name, stored, raw_dtype=None if value.ndim == 1 else qtype)
    if architecture == "llama":
        writer.add_rope_dimension_count(HIDDEN // HEADS)
    if architecture == "qwen3":
        writer.add_key_length(head_dim(architecture))
        writer.add_value_length(head_dim(architecture))
    write_byte_vocabulary(writer)
    for name, value in tensors.items():
        if architecture == "llama" and ".q_proj." in name:
            value = permute(value, HEADS)
        elif architecture == "llama" and ".k_proj." in name:
            value = permute(value, KV_HEADS)
        if value.ndim == 1 or qtype == gguf.GGMLQuantizationType.F32:
            writer.add_tensor(gguf_name(name), value)
        elif qtype == gguf.GGMLQuantizationType.Q4_K:
            writer.add_tensor(gguf_name(name), q4_k(*value.shape, rng), raw_dtype=qtype)
        else:
            writer.add_tensor(gguf_name(name), gguf.quants.quantize(value, qtype), raw_dtype=qtype)
    for name, value in (raw or {}).items():
        writer.add_tensor(gguf_name(name), value, raw_dtype=qtype)
    for name in extra:
        writer.add_tensor(name, np.ones(HIDDEN // HEADS // 2, np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# Pinned: the bounds below are this commit's files.
REPO, REVISION = "bartowski/SmolLM2-135M-Instruct-GGUF", "09816acd5d99df7be770d85ea30822623dab342c"


# Gemma's and the MoE architectures' files: each written as llama.cpp's converter writes its source
# (conversion/gemma.py, conversion/qwen.py, conversion/llama.py), and loaded against that source.


