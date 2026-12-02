"""fastino GLiDE's decision release read natively (`dew.decision.glide_source`): a tiny release of its shape
(a Qwen 3.5 text decoder stored under its wrapper's nesting with no head, `decision_config.json` with two
adjacent recurrent blocks, `readout.safetensors`), its prompt token for token and its option logits against
transformers' Qwen 3.5 text model run as the release's engine runs it (fastino/GLiDE-9B at ab54df5a,
glide/model.py, prompt.py and recurrent.py, written here apart), under check 1."""

import functools
import json
import os
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.traverse_util import flatten_dict
from map_judge import marked_seeds
from reference_error import as_given, assert_as_exact, dew_path

from dew.decision import Decide, DecisionInputs, Question, Score, SegmentLayout

TEMPLATE = Path(__file__).parent / "fixtures" / "glide" / "chat_template.jinja"
"""fastino/GLiDE-9B's chat template at ab54df5a, the release's own."""
LETTERS = tuple(chr(code) for code in range(ord("A"), ord("Z") + 1))
CODES = LETTERS
"""The tiny release's codes, one byte token each."""
ALL_CODES = (*LETTERS, *(first + second for first in LETTERS for second in LETTERS))[:255]
"""A release of GLiDE-9B's count of codes, 255: its letters, then pairs of them, each its own token."""
SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
LAYERS = ("linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention",
          "full_attention")
MIDLOOP = {"strategy": "euler", "conv": "A", "gamma": 1.0, "a": 1, "b": 4, "blocks": [[1, 2], [3, 4]],
           "passes": 2, "n_gate": 0, "n_lora": 0}
"""Two adjacent blocks of inclusive layers, as the release states its own, `a` and `b` their span, which its
engine reads none of beside `blocks`."""
PROMPTS = 32
"""The seeds of requests whose rows are laid out token for token."""
ANSWER_SEEDS = 8
"""The answer logits' check-1 seeds, Dew's decision against its own codes at each row's cue, sized by
`seeds_for` paired on armada."""
DRAWN_REQUESTS = 2
"""The request sets a check-1 draw scores together (`drawn`)."""
FULL_SCORES = 4
"""The drawn scores of all 255 levels whose prompts are laid out token for token."""
WORDS = ("refund", "cancel", "track", "other", "order", "charge", "pending", "gold", "late", "broken",
         "urgent", "a", "the", "was", "is", "not", "still", "customer", "ticket", "twice", "today", "low",
         "high")


def _tokenizer_files(directory: Path, codes: tuple[str, ...]) -> None:
    """A byte-level tokenizer with no merges (every byte one token, so every one-letter code is one), each
    longer code of `codes` a token of its own, the release's special tokens and its chat template, written
    into `directory`."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tokenizer = Tokenizer(models.BPE(vocab={symbol: index for index, symbol in enumerate(sorted(alphabet))},
                                     merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(list(SPECIALS[:3]))
    tokenizer.add_tokens(list(SPECIALS[3:]))
    tokenizer.add_tokens([code for code in codes if len(code) > 1])
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
        "bos_token": None, "add_prefix_space": False}))
    (directory / "chat_template.jinja").write_text(TEMPLATE.read_text())


def _config(vocab: int) -> dict:
    """The tiny release's config.json: GLiDE-9B's fields at a tiny size."""
    return {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "attention_bias": False,
            "attention_dropout": 0.0, "attn_output_gate": True, "bos_token_id": None, "dtype": "float32",
            "eos_token_id": 2, "full_attention_interval": 3, "head_dim": 32, "hidden_act": "silu",
            "hidden_size": 32, "initializer_range": 0.02, "intermediate_size": 64,
            "layer_types": list(LAYERS),
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2,
            "linear_num_value_heads": 4, "linear_value_head_dim": 16, "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 4096, "mlp_only_layers": [], "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False, "num_attention_heads": 2, "num_hidden_layers": len(LAYERS),
            "num_key_value_heads": 1, "pad_token_id": None, "partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-6, "rope_parameters": {"mrope_interleaved": True, "mrope_section": [2, 1, 1],
                                                      "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                                                      "rope_type": "default"},
            "tie_word_embeddings": False, "use_cache": True, "vocab_size": vocab}


@functools.cache
def release(codes: tuple[str, ...] = CODES) -> Path:
    """The tiny release of `codes`, written once: its tokenizer, config, every weight drawn off its
    initializer (matrices at their fan-in's scale, every vector off zero and one), stored as transformers
    saves a Qwen 3.5 text model (`model.language_model.`) and with no head, its decision config and
    readout."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    directory = Path(tempfile.mkdtemp(prefix="glide-tiny-"))
    _tokenizer_files(directory, codes)
    vocab = len(AutoTokenizer.from_pretrained(directory))
    config = _config(vocab)
    (directory / "config.json").write_text(json.dumps(config))
    model = Qwen3_5TextModel(Qwen3_5TextConfig(**config))
    rng = np.random.default_rng(15049)
    tensors = {}
    for name, value in model.state_dict().items():
        shape = tuple(value.shape)
        if name.endswith("A_log"):
            drawn = np.log(rng.uniform(1.0, 16.0, shape))
        elif len(shape) == 1:
            drawn = rng.normal(0.3, 0.4, shape)
        else:
            drawn = rng.normal(0.0, 1.0, shape) / np.sqrt(np.prod(shape[1:]))
        tensors[f"model.language_model.{name}"] = torch.from_numpy(drawn.astype(np.float32))
    save_file(tensors, str(directory / "model.safetensors"))
    written = AutoTokenizer.from_pretrained(directory)
    ids = [written.encode(code, add_special_tokens=False)[0] for code in codes]
    (directory / "decision_config.json").write_text(json.dumps({
        "format_version": 1, "attention_mode": "noncausal_full_attention", "pooling": "last",
        "prompt_format": "quick-empty-think-medium-v1", "codes": list(codes), "token_ids": ids,
        "temperature": 1.0, "midloop": MIDLOOP, "model_name": "glide-tiny"}))
    readout = rng.normal(0.0, 1.0, (len(codes), config["hidden_size"])) / np.sqrt(config["hidden_size"])
    save_file({"weight": torch.from_numpy(readout.astype(np.float32))},
              str(directory / "readout.safetensors"))
    return directory


@functools.cache
def decide(codes: tuple[str, ...] = CODES) -> Decide:
    """The tiny release of `codes`, read by Dew."""
    with jax.ensure_compile_time_eval():
        return Decide.from_pretrained(release(codes), dtype="float32")


def requests(seed: int) -> list[tuple[object, dict]]:
    """A seed's rows: a state (text, an object, or null) and one question each, a choice (its descriptions
    text, none, or its key, its last ending in spaces at times), a noul (its criteria given, a truth value,
    falsy or none) and a score (its levels text, empty, a number or a truth value), its instructions text or
    an object, of drawn words."""
    rng = np.random.default_rng([15049, seed])

    def words(count: int) -> str:
        return " ".join(str(word) for word in rng.choice(WORDS, count))

    state = (None if seed % 5 == 4 else words(int(rng.integers(3, 12))) if seed % 2
             else {"ticket": words(6), "tier": words(1)})
    keys = list(dict.fromkeys(str(word) for word in rng.choice(WORDS, 5)))[:int(rng.integers(2, 5))]
    described = {key: [words(3), None, key][int(rng.integers(3))] for key in keys}
    if seed % 3 == 1:
        described[keys[-1]] = words(2) + "   "
    instructions = words(5) if seed % 3 else {"goal": words(3), "note": words(2)}
    noul = {"type": "noul", "instructions": words(4)}
    if seed % 6 == 5:
        noul["criteria"] = {"true": True, "false": words(2)}
    elif seed % 2:
        noul["criteria"] = {"true": words(2), "false": words(2)}
    elif seed % 4 == 2:
        noul["criteria"] = {"true": "", "false": None}
    levels = [words(2), "", 3, True] if seed % 4 == 3 else [words(2) for _ in range(3)]
    return [(state, {"type": "choice", "instructions": instructions, "criteria": described}),
            (state, noul),
            (state, {"type": "score", "instructions": words(3), "criteria": levels})]


def score_requests(seed: int) -> list[tuple[object, dict]]:
    """A seed's scores of the counts and forms outside Jev's: one level, twelve levels, and an object keyed by
    numeric level out of their order, under a drawn state, which the prompt is laid out of token for
    token (the code logits' parity is the drawn requests', `requests`)."""
    rng = np.random.default_rng([15050, seed])

    def words(count: int) -> str:
        return " ".join(str(word) for word in rng.choice(WORDS, count))

    state = words(int(rng.integers(3, 12)))
    return [(state, {"type": "score", "instructions": words(3), "criteria": levels})
            for levels in ([words(1)], [words(1) for _ in range(12)],
                           {"10": words(2), "2": words(1), "0.5": words(2), "2.0": words(1)})]


def _options(question: dict) -> list[tuple[str, str]]:
    """The release's options of a question (glide/prompt.py `options_for`)."""
    kind, criteria = question["type"], question.get("criteria") or {}
    if kind == "noul":
        return [(name, str(criteria.get(name) or default))
                for name, default in (("true", "Yes"), ("false", "No"))]
    if kind == "score":
        # A list, or an object keyed by numeric level, its levels in the order of their numbers.
        levels = criteria if isinstance(criteria, list) else [
            criteria[key] for key in sorted(criteria, key=float)]
        return [(str(index), str(level)) for index, level in enumerate(levels)]
    return [(key, value if isinstance(value, str) and value else
             json.dumps(value, ensure_ascii=False) if value not in (None, "") else key)
            for key, value in criteria.items()]


def engine_prompt(tokenizer, state, question: dict, codes=CODES) -> str:
    """The release's prompt (glide/prompt.py `Prompter.text`, `body`, `as_text`), its options under
    `codes`."""
    instructions = question.get("instructions", "")
    if isinstance(instructions, dict):
        instructions = "\n".join(f"{key}: {value if isinstance(value, str) else json.dumps(value)}"
                                 for key, value in instructions.items())
    lines = [f"({code}) {key}" if text == key else f"({code}) {key}: {text}"
             for code, (key, text) in zip(codes, _options(question), strict=False)]
    stated = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    body = f"Context:\n{stated}\n\nQuestion: {instructions}\n\nOptions:\n" + "\n".join(lines)
    body = body.rstrip() + "\n\nThink it through briefly, then answer with the option letter only."
    chat = tokenizer.apply_chat_template([{"role": "user", "content": body}], add_generation_prompt=True,
                                         tokenize=False, enable_thinking=True, reasoning_effort="medium")
    opened = chat.rstrip().endswith("<think>") or "<think>" not in tokenizer.get_vocab()
    opener = "" if opened else "<think>\n"
    return chat + opener + "\n</think>\n\nAnswer: ("


@functools.cache
def engine_tokenizer(directory: Path | None = None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(directory or release())


def engine_rows(seed: int, directory: Path | None = None) -> list[list[int]]:
    """A seed's rows as the release's engine tokenizes them."""
    return engine_prompt_ids(requests(seed), directory or release())


def engine_prompt_ids(pairs, directory: Path) -> list[list[int]]:
    """`pairs` of a state and a question as a release's engine tokenizes their prompts."""
    tokenizer, codes = engine_tokenizer(directory), _decision_config(directory)["codes"]
    return tokenizer([engine_prompt(tokenizer, state, question, codes) for state, question in pairs],
                     add_special_tokens=False)["input_ids"]


def _decision_config(directory: Path) -> dict:
    return json.loads((directory / "decision_config.json").read_text())


@functools.cache
def engine(dtype: str, directory: Path | None = None):
    """transformers' Qwen 3.5 text model of a release (the tiny one where None) in `dtype`, on the host,
    and its readout, its tensors read from their shards by the release's index (glide/model.py
    `_WeightReader`) under the wrapper's nesting."""
    import torch
    from safetensors.torch import load_file
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    directory = directory or release()
    config = Qwen3_5TextConfig(**json.loads((directory / "config.json").read_text()))
    config._attn_implementation = "sdpa"
    wide = getattr(torch, dtype)
    with torch.device("meta"):
        model = Qwen3_5TextModel(config)
    shards = sorted({*json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
                     .values()}) if (directory / "model.safetensors.index.json").is_file() else [
        "model.safetensors"]
    stored = {}
    for shard in shards:
        stored.update({name.removeprefix("model.language_model."): value.to(wide)
                       for name, value in load_file(str(directory / shard)).items()})
    model.load_state_dict(stored, assign=True)
    for module in model.modules():
        if hasattr(module, "inv_freq") and hasattr(module, "rope_type"):
            # Its rotary buffers, which no checkpoint stores, drawn again off the meta device.
            inv, scale = module.compute_default_rope_parameters(module.config)
            module.inv_freq, module.original_inv_freq, module.attention_scaling = inv, inv.clone(), scale
    readout = load_file(str(directory / "readout.safetensors"))["weight"].to(wide)
    return model.eval(), readout


def engine_logits(dtype: str, rows: list[list[int]], directory: Path | None = None) -> np.ndarray:
    """The release's engine's code logits of `rows`, the last position's (`engine_codes`)."""
    return np.stack([codes[-1] for codes in engine_codes(dtype, rows, directory)])


def engine_codes(dtype: str, rows: list[list[int]], directory: Path | None = None) -> list[np.ndarray]:
    """The release's engine's code logits at every real position of each of `rows`, `[len(row), codes]`
    (glide/model.py `_Network.forward`, `left_pad`, `attention_masks`, `position_ids`; recurrent.py's
    `RecurrentTextModel.forward` and `_lerp`): left padded, full attention reading every real token both
    ways, the linear layers their pads zeroed, each block of `MIDLOOP` run as damped Euler passes, each
    position's normed state read out by the codes' rows, the last position's the engine's answer."""
    import torch

    model, readout = engine(dtype, directory)
    midloop = _decision_config(directory or release()).get("midloop") or {"blocks": [], "passes": 1}
    width = max(len(row) for row in rows)
    tokens = torch.zeros((len(rows), width), dtype=torch.long)
    padding = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        tokens[index, width - len(row):] = torch.tensor(row)
        padding[index, width - len(row):] = 1
    masks = {"full_attention": padding[:, None, None, :].bool(),
             "linear_attention": None if bool(padding.all()) else padding}
    positions = (padding.cumsum(-1) - 1).clamp(min=0)[None].expand(4, len(rows), -1)
    text_positions, positions = positions[0], positions[1:]
    blocks = sorted(((first, last) for first, last in midloop["blocks"]), key=lambda block: block[1])
    passes = midloop["passes"]

    def lerp(state, out, share):
        held = state.to(torch.promote_types(state.dtype, torch.float32))
        return (held + share * (out.to(held.dtype) - held)).to(state.dtype)

    with torch.no_grad():
        hidden = model.embed_tokens(tokens)
        rotary = model.rotary_emb(hidden, positions)
        kinds = model.config.layer_types

        def run(index, state):
            return model.layers[index](state, position_embeddings=rotary, attention_mask=masks[kinds[index]],
                                       position_ids=text_positions, past_key_values=None, use_cache=False)

        entered = {}
        for index in range(model.config.num_hidden_layers):
            for block, (first, _) in enumerate(blocks):
                if index == first:
                    entered[block] = hidden
            hidden = run(index, hidden)
            for block, (first, last) in enumerate(blocks):
                if index == last and passes > 1:
                    state = entered[block]
                    for step in range(1, passes + 1):
                        out = hidden
                        if step > 1:
                            out = state
                            for layer in range(first, last + 1):
                                out = run(layer, out)
                        state = lerp(state, out, 1.0 / passes)
                    hidden = state
        codes = model.norm(hidden) @ readout.T
        codes = codes.numpy() if dtype == "float64" else codes.float().numpy()
        return [codes[index, width - len(row):] for index, row in enumerate(rows)]


@functools.cache
def exact_weights(directory: Path) -> tuple[dict, np.ndarray]:
    """A release's tensors in float64, by the decoder's own names, and its readout."""
    import torch
    from safetensors.torch import load_file

    index = directory / "model.safetensors.index.json"
    shards = (sorted({*json.loads(index.read_text())["weight_map"].values()}) if index.is_file()
              else ["model.safetensors"])
    weights = {}
    for shard in shards:
        weights.update({name.removeprefix("model.language_model."): value.to(torch.float64).numpy()
                        for name, value in load_file(str(directory / shard)).items()})
    return weights, load_file(str(directory / "readout.safetensors"))["weight"].to(torch.float64).numpy()


def exact_logits(rows: list[list[int]], directory: Path | None = None) -> np.ndarray:
    """A release's code logits of `rows` in float64, the last position's (`exact_codes`)."""
    return np.stack([codes[-1] for codes in exact_codes(rows, directory)])


def exact_codes(rows: list[list[int]], directory: Path | None = None) -> list[np.ndarray]:
    """A release's code logits at every position of each of `rows` in float64, written here apart from
    transformers (which computes its norms, rotary and delta rule in float32 whatever its dtype) from Qwen
    3.5's text model as transformers v5.17.0 defines it and the release's engine runs it: each row alone,
    its full attention reading every one of its tokens both ways, its gated delta nets from an empty state,
    each `midloop` block taken in damped Euler passes, every position's normed state read out by the codes'
    rows."""
    directory = directory or release()
    config = json.loads((directory / "config.json").read_text())
    weights, readout = exact_weights(directory)
    midloop = _decision_config(directory).get("midloop") or {"blocks": [], "passes": 1}
    return [_exact_row(np.asarray(row), config, weights, readout, midloop) for row in rows]


def _exact_row(ids: np.ndarray, config: dict, weights: dict, readout: np.ndarray,
               midloop: dict) -> np.ndarray:
    eps, length, head = config["rms_norm_eps"], len(ids), config["head_dim"]

    def norm(x, scale):
        return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps) * (1.0 + scale)

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def silu(x):
        return x * sigmoid(x)

    rope = config["rope_parameters"]
    turned = int(head * rope.get("partial_rotary_factor", 1.0))
    angles = np.arange(length, dtype=np.float64)[:, None] / rope["rope_theta"] ** (
        np.arange(0, turned, 2, dtype=np.float64) / turned)[None]
    cos, sin = (np.concatenate([fn(angles)] * 2, -1)[:, None] for fn in (np.cos, np.sin))

    def rotated(x):
        part, rest = x[..., :turned], x[..., turned:]
        half = turned // 2
        swapped = np.concatenate([-part[..., half:], part[..., :half]], -1)
        return np.concatenate([part * cos + swapped * sin, rest], -1)

    def attention(prefix, x):
        heads, kv = config["num_attention_heads"], config["num_key_value_heads"]
        both = (x @ weights[prefix + "q_proj.weight"].T).reshape(length, heads, 2 * head)
        gate = both[..., head:].reshape(length, heads * head)
        query = rotated(norm(both[..., :head], weights[prefix + "q_norm.weight"]))
        key = rotated(norm((x @ weights[prefix + "k_proj.weight"].T).reshape(length, kv, head),
                           weights[prefix + "k_norm.weight"]))
        value = (x @ weights[prefix + "v_proj.weight"].T).reshape(length, kv, head)
        key, value = (np.repeat(each, heads // kv, axis=1) for each in (key, value))
        scores = np.einsum("thd,shd->hts", query, key) * head ** -0.5
        probabilities = np.exp(scores - scores.max(-1, keepdims=True))
        probabilities /= probabilities.sum(-1, keepdims=True)
        mixed = np.einsum("hts,shd->thd", probabilities, value).reshape(length, heads * head)
        return (mixed * sigmoid(gate)) @ weights[prefix + "o_proj.weight"].T

    def delta_net(prefix, x):
        keys, values = config["linear_num_key_heads"], config["linear_num_value_heads"]
        width, depth, taps = config["linear_key_head_dim"], config["linear_value_head_dim"], config[
            "linear_conv_kernel_dim"]
        mixed = x @ weights[prefix + "in_proj_qkv.weight"].T
        kernel = weights[prefix + "conv1d.weight"][:, 0, :]
        padded = np.concatenate([np.zeros((taps - 1, mixed.shape[1])), mixed])
        # Each position's causal window of `taps` inputs, against the kernel's taps.
        windows = np.lib.stride_tricks.sliding_window_view(padded, taps, axis=0)
        convolved = silu(np.einsum("lct,ct->lc", windows, kernel))
        query, key, value = np.split(convolved, [keys * width, 2 * keys * width], -1)
        query, key = (each.reshape(length, keys, width) for each in (query, key))
        value = value.reshape(length, values, depth)
        gate = (x @ weights[prefix + "in_proj_z.weight"].T).reshape(length, values, depth)
        beta = sigmoid(x @ weights[prefix + "in_proj_b.weight"].T)
        decay = -np.exp(weights[prefix + "A_log"]) * np.logaddexp(
            0.0, x @ weights[prefix + "in_proj_a.weight"].T + weights[prefix + "dt_bias"])
        query, key = (np.repeat(each, values // keys, axis=1) for each in (query, key))
        query, key = (each / np.sqrt(np.sum(each * each, -1, keepdims=True) + 1e-6) for each in (query, key))
        query = query / np.sqrt(width)
        state, out = np.zeros((values, width, depth)), np.zeros((length, values, depth))
        for at in range(length):
            state = state * np.exp(decay[at])[:, None, None]
            remembered = np.einsum("hkv,hk->hv", state, key[at])
            state = state + key[at][:, :, None] * ((value[at] - remembered) * beta[at][:, None])[:, None, :]
            out[at] = np.einsum("hkv,hk->hv", state, query[at])
        normed = out / np.sqrt(np.mean(out * out, -1, keepdims=True) + eps) * weights[prefix + "norm.weight"]
        return (normed * silu(gate)).reshape(length, values * depth) @ weights[prefix + "out_proj.weight"].T

    def layer(index, h):
        prefix = f"layers.{index}."
        x = norm(h, weights[prefix + "input_layernorm.weight"])
        h = h + (attention(prefix + "self_attn.", x) if config["layer_types"][index] == "full_attention"
                 else delta_net(prefix + "linear_attn.", x))
        x = norm(h, weights[prefix + "post_attention_layernorm.weight"])
        up = silu(x @ weights[prefix + "mlp.gate_proj.weight"].T) * (
            x @ weights[prefix + "mlp.up_proj.weight"].T)
        return h + up @ weights[prefix + "mlp.down_proj.weight"].T

    blocks = dict(midloop["blocks"])
    passes, h, index = midloop["passes"], weights["embed_tokens.weight"][ids], 0
    while index < config["num_hidden_layers"]:
        if index in blocks and passes > 1:
            last = blocks[index]
            for _ in range(passes):
                out = h
                for each in range(index, last + 1):
                    out = layer(each, out)
                h = h + (out - h) / passes
            index = last + 1
            continue
        h, index = layer(index, h), index + 1
    return norm(h, weights["norm.weight"]) @ readout.T


def _option_logits(logits: np.ndarray, pairs) -> np.ndarray:
    """Each row's logits of its question's options of `pairs`, one after another."""
    return np.concatenate([row[:len(_options(question))]
                           for row, (_, question) in zip(logits, pairs, strict=True)])


def dew_rows(seed: int) -> list:
    """A seed's rows as Dew lays them out (`Decide.layout`)."""
    return _laid(decide(), requests(seed))


def _laid(task: Decide, pairs) -> list:
    """`pairs` of a state and a question laid out by `task`'s layout, a row each (`SegmentLayout.rows`)."""
    layout = task.layout
    assert isinstance(layout, SegmentLayout)
    return [row for state, question in pairs for row in layout.rows(
        task.tokenizer, task.specials, state, {"asked": Question.from_wire(question)})]


def collated(task: Decide, rows) -> DecisionInputs:
    """`rows` in one right-padded batch, its tokens padded to a multiple of 256, so seeds of nearby lengths
    share one program."""
    longest = max(len(row.tokens) for row in rows)
    return DecisionInputs.collate(rows, task.specials.pad, width=-(-longest // 256) * 256)


_COMPILED: dict[int, object] = {}
_CODES: dict[int, object] = {}


def dew_codes(task: Decide, pairs) -> list[np.ndarray]:
    """Dew's code logits at every real position of each row of `pairs`, `[len(row), codes]`: its backbone's
    final states (`DecisionModel.states`, compiled whole) read out by its readout's rows."""
    rows = _laid(task, pairs)
    [readout] = [jnp.asarray(leaf, jnp.float32) for path, leaf in
                 flatten_dict(dict(task.variables["params"])).items() if path[-1] == "rows"]

    def codes(variables, inputs):
        states = jnp.asarray(task.model.states(variables, inputs), jnp.float32)
        return jnp.einsum("bld,kd->blk", states, readout, precision="highest")

    forward = _CODES.setdefault(id(task.model), jax.jit(codes))
    held = np.asarray(forward(task.variables, collated(task, rows)))
    return [held[index, :len(row.tokens)] for index, row in enumerate(rows)]


def dew_scored(task: Decide, rows) -> np.ndarray:
    """Dew's logits of `rows`, one batch (`collated`), its model's forward compiled whole as its users run
    it (`jax.jit`), each question's row."""
    forward = _COMPILED.setdefault(id(task.model), jax.jit(task.model.logits))
    return np.asarray(forward(task.variables, collated(task, rows)))[:, 0]


def drawn(seed: int) -> list[tuple[object, dict]]:
    """A check-1 draw's rows: `DRAWN_REQUESTS` seeds' requests, one after another."""
    return [pair for each in range(DRAWN_REQUESTS) for pair in requests(DRAWN_REQUESTS * seed + each)]


def dew_logits(seed: np.ndarray) -> np.ndarray:
    """Dew's option logits of a draw's rows (`drawn`), collated into one right-padded batch."""
    pairs = drawn(int(seed))
    return _option_logits(dew_scored(decide(), _laid(decide(), pairs)), pairs)


def test_a_glide_release_lays_out_its_prompt_token_for_token():
    """Every row of every seed's requests is the release's engine's prompt token for token, Dew's layout
    from the release's tokenizer and template (an empty system message renders nothing at medium effort),
    the empty thought closed and the answer's cue last, a choice's bare lines where a description is none
    or its key, a noul's Yes and No, a score's levels, an object's instructions a line a field; and so are
    scores of one level, of twelve, and of levels keyed by number, read in their numbers' order."""
    for seed in range(PROMPTS):
        for encoded, expected in zip(dew_rows(seed), engine_rows(seed), strict=True):
            assert list(encoded.tokens) == expected, seed
        scores = score_requests(seed)
        laid = [list(row.tokens) for row in _laid(decide(), scores)]
        assert laid == engine_prompt_ids(scores, release()), seed


def _flat(codes: list[np.ndarray]) -> np.ndarray:
    """Each row's codes at each of its positions, one row after another."""
    return np.concatenate([np.ravel(each) for each in codes])


@pytest.mark.check1_shards(seeds=256, per_task=32)
def test_a_glide_release_reads_its_codes_as_its_engine_does(request):
    """The tiny release's code logits at every position of every row, its rows of unequal lengths in one
    batch, are its engine's (transformers' Qwen 3.5 text model run as the release runs it; check 1, each row
    alone in float64 the truth, written apart, `exact_codes`): its tensors read under the wrapper's nesting
    with no head, its full attention reading the row both ways, its two adjacent blocks each two damped Euler
    passes, the first's state moved too, each position's normed state read out by the codes' rows. Every
    position is read, not the answer's alone: the engine's float32 error varies some thirtyfold from one row
    to the next, and a draw of a few rows' answers alone leaves the paired ratio unresolved at any count; read
    at every position it sizes 256 seeds (`seeds_for` paired on armada), drawn by map tasks of 32
    (`check1_shards`)."""
    def engine_arm(seed):
        # Run as given, on the host, its seed a value: the requests it lays out are the draw's.
        return _flat(engine_codes("float32", engine_prompt_ids(drawn(int(seed)), release())))

    def exact(seed):
        return _flat(exact_codes(engine_prompt_ids(drawn(int(seed)), release())))

    def dew(seed):
        return _flat(dew_codes(decide(), drawn(int(seed))))

    assert_as_exact(as_given(dew), as_given(engine_arm), lambda seed: (np.asarray(seed, np.int64),),
                    "a GLiDE release's code logits", seeds=marked_seeds(request), truth_fn=as_given(exact))


def test_a_glide_release_answers_by_its_codes_at_each_rows_cue():
    """Dew's decision logits of a draw's questions (`DecisionModel.logits`, the readout at each row's answer
    cue) are its own code logits at each row's last real position, each question's options' (`dew_codes`):
    an invariance of Dew's own paths (`dew_path`), the truth the release's float64 run's (`exact_logits`)."""
    def at_cues(seed):
        pairs = drawn(int(seed))
        return _option_logits(np.stack([codes[-1] for codes in dew_codes(decide(), pairs)]), pairs)

    def exact(seed):
        pairs = drawn(int(seed))
        return _option_logits(exact_logits(engine_prompt_ids(pairs, release())), pairs)

    assert_as_exact(as_given(dew_logits), dew_path(as_given(at_cues)),
                    lambda seed: (np.asarray(seed, np.int64),), "a GLiDE release's answers at its cues",
                    seeds=ANSWER_SEEDS, truth_fn=as_given(exact))


def test_a_glide_release_is_refused_what_its_engine_does_not_run():
    """A release stating another attention, pooling or prompt than its engine's, a gated recurrence or codes
    its tokenizer does not write as their ids is refused before any weight is read, and one without its
    readout is refused, never read with rows of its own."""
    for change in ({"attention_mode": "causal"}, {"pooling": "mean"}, {"prompt_format": "other"},
                   {"midloop": {**MIDLOOP, "n_gate": 1}}, {"token_ids": [9, *json.loads(
                       (release() / "decision_config.json").read_text())["token_ids"][1:]]}, None):
        directory = _released_with(change or {})
        if change is None:
            # A release without its readout: its rows are the release's, never drawn.
            (directory / "readout.safetensors").unlink()
        with pytest.raises((ValueError, FileNotFoundError)):
            Decide.from_pretrained(directory, dtype="float32")


def full_score(seed: int) -> list[tuple[object, dict]]:
    """A seed's score of 255 levels under a drawn state, each level a drawn word or its own number (a line of
    the number alone)."""
    rng = np.random.default_rng([15050, seed])
    state = " ".join(str(word) for word in rng.choice(WORDS, 6))
    levels = [str(rng.choice(WORDS)) if rng.random() < 0.5 else index for index in range(len(ALL_CODES))]
    return [(state, {"type": "score", "instructions": "rate the ticket", "criteria": levels})]


def test_a_glide_release_lays_out_a_score_of_as_many_levels_as_its_codes():
    """A release of GLiDE-9B's 255 codes, each longer one its tokenizer's own token, lays out a score of 255
    levels token for token as its engine's prompt, its last level lettered by the last code: a score's
    levels are as many as its layout's codes letter, not Jev's ten (`test_a_glide_release_answers_as_many_
    levels_as_its_codes_and_refuses_one_more` answers it; its option logits' parity is the drawn requests'
    site's, the readout one product over the answer state)."""
    task, directory = decide(ALL_CODES), release(ALL_CODES)
    for seed in range(FULL_SCORES):
        laid = [list(row.tokens) for row in _laid(task, full_score(seed))]
        assert laid == engine_prompt_ids(full_score(seed), directory), seed


@pytest.mark.parametrize("codes", [ALL_CODES, CODES], ids=["255 codes", "26 codes"])
def test_a_glide_release_answers_as_many_levels_as_its_codes_and_refuses_one_more(codes):
    """A release answers a score of as many levels as its codes letter, the 255 of GLiDE-9B's count or the
    26 of a smaller release, a probability each, and refuses one of a level more by the same call."""
    task = decide(codes)
    fits, over = (Score("rate", [f"level {index}" for index in range(count)])
                  for count in (len(codes), len(codes) + 1))
    assert len(task("a ticket", {"q": fits})["q"].probabilities) == len(codes)
    with pytest.raises(ValueError):
        task("a ticket", {"q": over})


def test_a_glide_score_of_one_level_is_certain_and_eleven_are_answered_outside_jevs_bounds():
    """A score of one level answers its only level, as Jev's own endpoint (`strict`) answers it too: an
    expected level of 0 and Jev's confidence 1, an even spread over one level being none to divide by. One
    of eleven levels, which the release's codes letter, answers each; Jev's endpoint refuses it (1 to 10)."""
    one = {"state": "a ticket", "questions": {"q": {"type": "score", "instructions": "rate",
                                                     "criteria": ["only"]}}}
    levels = [str(level) for level in range(11)]
    eleven = {**one, "questions": {"q": {**one["questions"]["q"], "criteria": levels}}}
    for strict in (False, True):
        answer = decide().systemone(one, strict=strict)["answers"]["q"]
        assert (answer["score"], answer["confidence"], answer["probabilities"]) == (0.0, 1.0, {"0": 1.0})
    assert list(decide().systemone(eleven)["answers"]["q"]["probabilities"]) == levels
    with pytest.raises(ValueError):
        decide().systemone(eleven, strict=True)


def _released_with(change: dict) -> Path:
    """The tiny release beside a decision config of its own: the release's own with `change` over it."""
    directory = Path(tempfile.mkdtemp(prefix="glide-changed-"))
    for path in release().iterdir():
        (directory / path.name).symlink_to(path)
    stated = json.loads((release() / "decision_config.json").read_text())
    (directory / "decision_config.json").unlink()
    (directory / "decision_config.json").write_text(json.dumps({**stated, **change}))
    return directory


def test_a_glide_release_reads_its_own_readout_rows():
    """The release's readout is its `readout.safetensors` `weight`, its codes' rows in their order, read bit
    for bit into Dew's head (`CodeReadout.rows`), not drawn."""
    import torch
    from flax.traverse_util import flatten_dict
    from safetensors.torch import load_file

    stored = load_file(str(release() / "readout.safetensors"))["weight"].to(torch.float32).numpy()
    [rows] = [leaf for path, leaf in flatten_dict(dict(decide().variables)).items() if path[-1] == "rows"]
    np.testing.assert_array_equal(np.asarray(rows), stored)


def test_a_glide_release_applies_its_temperature_as_its_engine_does():
    """A release's temperature is applied as stated, past the bounds a fitted temperature is held in: the
    engine divides its logits by it whatever it is (glide/model.py `_softmax`)."""
    with jax.ensure_compile_time_eval():
        task = Decide.from_pretrained(_released_with({"temperature": 7.0}), dtype="float32")
    assert task.calibration.temperatures.of("choice", 3) == 7.0


REAL = "fastino/GLiDE-9B"
REAL_REVISION = "ab54df5acba0eebf7df45560ffdaacd64e32df3b"
README_REQUEST = (
    {"ticket": "I was charged twice for order #4821 and the second charge is still pending.",
     "customer_tier": "gold"},
    {"intent": {"type": "choice", "instructions": "What does the customer want?",
                "criteria": {"refund": "Get money back", "cancel": "Cancel the order",
                             "track": "Track a delivery", "other": "Something else"}},
     "urgent": {"type": "noul", "instructions": "Should this ticket be escalated today?"},
     "priority": {"type": "score", "instructions": "What support priority should this ticket get?",
                  "criteria": ["low: no impact on the customer", "medium: the customer is inconvenienced",
                               "high: the customer has lost money or cannot use the service"]}})
"""The release's model card's public request (README.md at ab54df5a)."""
REAL_SEEDS = 8
"""The released checkpoint's check-1 seeds, not sized: no GPU qualification runs it."""


@functools.cache
def released() -> tuple[Path, Decide]:
    """GLiDE-9B at its pinned revision: its snapshot, and Dew's task of it, read in its own bfloat16."""
    from huggingface_hub import snapshot_download

    directory = Path(snapshot_download(REAL, revision=REAL_REVISION))
    with jax.ensure_compile_time_eval():
        return directory, Decide.from_pretrained(REAL, revision=REAL_REVISION, dtype="bfloat16")


def _receipt(marker: str, value) -> None:
    """A line of the released checkpoint's receipt, which its GPU job's log keeps (run with `-s`)."""
    print(f"GLIDE-RECEIPT {marker} {json.dumps(value, ensure_ascii=False, default=str)}", flush=True)


def _real_requests(seed: int) -> list[tuple[object, dict]]:
    """The released checkpoint's rows of seed `seed`: the model card's request's three questions at seed 0,
    else a drawn public request's (`requests`)."""
    state, wire = README_REQUEST
    return [(state, question) for question in wire.values()] if seed == 0 else requests(seed)


REAL_MARKS = (pytest.mark.network,
              pytest.mark.skipif(not os.environ.get("DEW_NETWORK_TESTS"),
                                 reason="downloads the 16 GB GLiDE-9B checkpoint"),
              pytest.mark.gpu(reason="its 9B backbone serves on a GPU, its engine's reference on the host"))
"""A released-checkpoint test's marks: the network lane's (`-m network`), with its download asked for."""


def _real(test):
    for mark in reversed(REAL_MARKS):
        test = mark(test)
    return test


@_real
def test_the_released_glide_9b_reads_its_codes_and_prompts_and_answers_its_ticket_as_its_engine_does():
    """GLiDE-9B at ab54df5a served by Dew, checked exactly, no statistics: its 255 codes in the release's
    order, each the release's token as its tokenizer writes it and as Dew's readout reads it; the model card's
    request and drawn public requests, each row Dew's layout token for token the engine's prompt; and the
    model card's one ticket answered by Dew's task (`Decide.__call__`) ranking each question's declared
    options as its engine ranks them (transformers' Qwen 3.5 text model run as the release runs it, in its
    bfloat16). Each step leaves a receipt line (`_receipt`): LOAD, SEMANTICS, ANSWERS."""
    directory, task = released()
    stated = _decision_config(directory)
    codes, token_ids = stated["codes"], stated["token_ids"]
    tokenizer = engine_tokenizer(directory)
    _receipt("LOAD", {"repo": REAL, "revision": REAL_REVISION, "head": type(task.model.head).__name__,
                      "codes": len(codes), "loop": task.model.backbone.loop})
    written = [tokenizer.encode(code, add_special_tokens=False) for code in codes]
    assert written == [[token] for token in token_ids]
    assert tuple(task.model.head.label_ids) == tuple(token_ids)
    for seed in range(REAL_SEEDS):
        pairs = _real_requests(seed)
        assert [list(row.tokens) for row in _laid(task, pairs)] == engine_prompt_ids(pairs, directory), seed
    _receipt("SEMANTICS", {"codes_in_release_order": True, "prompt_rows_token_for_token": REAL_SEEDS})
    state, wire = README_REQUEST
    answers = task(state, {key: Question.from_wire(question) for key, question in wire.items()})
    ranked = engine_logits("bfloat16", engine_prompt_ids(_real_requests(0), directory), directory)
    told = {}
    for (key, question), scores in zip(wire.items(), ranked, strict=True):
        # The engine's options in its own order; Dew's answer names its probabilities by the question's.
        options = [name for name, _ in _options(question)]
        held = np.asarray(answers[key].probabilities).tolist()
        named = dict(zip(Question.from_wire(question).options, held, strict=True))
        engine_order = [options[index] for index in np.argsort(-scores[:len(options)], kind="stable")]
        assert sorted(options, key=lambda name: -named[name]) == engine_order, key
        told[key] = {"choice": max(options, key=lambda name: named[name]),
                     "probabilities": {name: round(named[name], 4) for name in options}}
    _receipt("ANSWERS", told)


@_real
def test_the_released_glide_9b_reads_its_codes_on_par_with_its_engine():
    """GLiDE-9B's code logits at every position of the model card's request's and drawn public requests'
    rows, Dew's on par with its engine's in its bfloat16 against a float64 run written apart (check 1, the
    statistical check, apart from the exact ones beside it): the tiny release's site's reading
    (`test_a_glide_release_reads_its_codes_as_its_engine_does`). Its count, REAL_SEEDS, is not sized: no GPU
    qualification runs it. It leaves a CHECK1 receipt line."""
    directory, task = released()

    def dew_arm(seed):
        return _flat(dew_codes(task, _real_requests(int(seed))))

    def engine_arm(seed):
        ids = engine_prompt_ids(_real_requests(int(seed)), directory)
        return _flat(engine_codes("bfloat16", ids, directory))

    def exact(seed):
        return _flat(exact_codes(engine_prompt_ids(_real_requests(int(seed)), directory), directory))

    evaluated = assert_as_exact(as_given(dew_arm), as_given(engine_arm),
                                lambda seed: (np.asarray(seed, np.int64),), "GLiDE-9B's code logits",
                                seeds=REAL_SEEDS, truth_fn=as_given(exact), returns=True)
    assert evaluated is not None
    errors = {arm: float(np.sqrt(np.mean(np.concatenate([
        (np.ravel(leaves) - np.ravel(draw.truth[0])) ** 2 for draw in evaluated.values()
        for leaves in ([leaf for _, leaf in draw.dew] if arm == "dew" else draw.reference)]))))
        for arm in ("dew", "reference")}
    _receipt("CHECK1", {"seeds": REAL_SEEDS, "drawn": len(evaluated), "sized": False,
                        "rms_from_float64": errors, "ratio": errors["dew"] / errors["reference"]})
