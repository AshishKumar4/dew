"""Tier 3: transformers' own forward, run by torchax: `Pretrained.load` of an unregistered causal LM
no registered convention computes, and `Pretrained.load(..., fallback="torchax")` of any.

The offline cases build a tiny random GPT-NeoX, an architecture Dew has no
family for and whose rotary `inv_freq` is a buffer, save it the way
transformers saves any checkpoint, and load it back through the fallback.
The network case runs the released GPT-2, pinned to a commit.

Bounds. The fp32 forward is transformers' own op sequence run by torchax as
XLA ops, so only summation order separates the two. On the tiny model over
its fixed rows the logits differ by at most 2.8e-7 (magnitude 0.67), and
`LOGITS` is about twice that. The objective's loss (5.561) scores the
captured head input through `chunked_cross_entropy`'s own logsumexp and
lands one fp32 ulp (4.8e-7) from torch's.
"""

import contextlib
import copy
import dataclasses
import functools
import json
import math
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch
import transformers
from interop_support import token_draw
from jax.sharding import PartitionSpec as P
from model_support import attending
from reference_error import as_given, assert_as_exact, dew_path, torch_with_gradients, with_gradients

from _dew_torch.precision import float64, float64_twin
from dew.data.dataset import Loader
from dew.distributed.placement import Layout
from dew.interop import Pretrained
from dew.interop.pretrained import PretrainedFallback
from dew.interop.torchax_fallback import TransformersTierWarning
from dew.nn.backbones.decoder_stack import Loop
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.training import MeshSpec, Trainer

# CI runs this file in tasks of its own: torchax renames torch's privateuse1 backend process-wide.
pytestmark = pytest.mark.torchax

SEQ = 16
ROWS = 8
TINY = {"num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
        "intermediate_size": 256, "vocab_size": 256, "max_position_embeddings": 64}

HEAD_SEEDS, BF16_SEEDS = 512, 512
"""Each site's check-1 seeds, sized by `seeds_for` on armada: the most any of its cases took (the
softcap head's and GPT-NeoX's)."""


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """A random GPT-NeoX checkpoint on disk, and the torch model that wrote it."""
    torch.manual_seed(0)
    model = transformers.GPTNeoXForCausalLM(transformers.GPTNeoXConfig(**TINY)).eval()
    directory = tmp_path_factory.mktemp("neox")
    model.save_pretrained(directory)
    return directory, model


@pytest.fixture(scope="module")
def loaded(source):
    with pytest.warns(UserWarning):
        return Pretrained.load(source[0], fallback="torchax", dtype="float32")


@pytest.fixture(scope="module")
def tokens():
    return np.random.RandomState(0).randint(0, TINY["vocab_size"], (ROWS, SEQ + 1)).astype(np.int32)


def torch_logits(model, ids) -> np.ndarray:
    """`model`'s logits over `ids` at their own width in float64 numpy: a float32 model's exactly, a
    float64 twin's unrounded."""
    with torch.no_grad():
        return model(torch.from_numpy(np.asarray(ids, np.int64))).logits.double().numpy()


def objective_loss(objective, variables, tokens, *, scalar: bool = False):
    stats, _ = objective.loss(variables, {"text": tokens},
                              Step(step=jnp.int32(0), key=jax.random.key(1), ema=None))
    loss = objective.reduce_loss(stats)[0]
    return loss if scalar else float(loss)


def token_draws(tokens):
    """Check 1's draw of token rows: `tokens` (the fixture's) at seed 0, else rows of their shape
    drawn uniformly from the vocabulary; and the loss's cotangent, one, a step's."""
    def draw(seed):
        if seed == 0:
            return tokens, np.float32(1)
        rows = np.random.default_rng(seed).integers(0, TINY["vocab_size"], tokens.shape).astype(np.int32)
        return rows, np.float32(1)

    return draw


def loss_and_gradients(loaded, model, params):
    """A draw's LM loss of the fallback-loaded model and its gradient for each parameter `model`
    (its torch twin) names under the draw's cotangent (`with_gradients`), the loss as `[1]`: the
    function check 1 holds against torch's step."""
    objective = LMObjective(loaded, seq_len=SEQ, ema_decay=None)

    @jax.jit
    def step(params, ids, cotangent):
        return with_gradients(lambda params: objective_loss(
            objective, {**loaded.variables, "params": params}, ids, scalar=True))(params, cotangent)

    names = [name for name, _ in model.named_parameters()]

    def dew_fn(ids, cotangent):
        value, grads = step(params, ids, cotangent)
        return {"loss": value[None]} | {name: grads[name] for name in names}

    return dew_fn


@pytest.mark.mesh
def test_trainer_steps_move_the_params_and_place_them_by_name(loaded, tokens):
    """AdamW through the Trainer on a fsdp x tensor mesh: the loss falls,
    every parameter moves, the rotary buffers come back bitwise, and the
    torch names take the specs the model's tensor-parallel plan gives them: a trainer built from Python
    takes the layout as the objective's model refines it (`Objective.placement`, ledger 2777)."""
    params, buffers = loaded.variables["params"], loaded.variables["buffers"]
    assert set(buffers) == {"gpt_neox.rotary_emb.inv_freq", "gpt_neox.rotary_emb.original_inv_freq"}
    assert not set(params) & set(buffers)
    objective = LMObjective(loaded, seq_len=SEQ, ema_decay=None)
    rows = math.lcm(ROWS, jax.device_count())
    batch = tokens[np.arange(rows) % ROWS]
    data = Loader(train=lambda partition: iter([{"text": batch}] * 4), val=None, records=rows, batch=rows)
    trainer = Trainer(objective, optax.adamw(1e-2), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=2, tensor=2), layout=Layout(min_shard=1))
    assert trainer.layout == objective.placement(Layout(min_shard=1)) != Layout(min_shard=1)

    state = trainer.fit(data, steps=4, log_every=1)

    assert objective_loss(objective, state.variables, batch) < objective_loss(
        objective, loaded.variables, batch)
    moved = state.variables["params"]
    assert all(bool(jnp.any(jnp.asarray(params[name]) != moved[name])) for name in params)
    for name, buffer in buffers.items():
        np.testing.assert_array_equal(np.asarray(state.variables["buffers"][name]), buffer)
    layer = "gpt_neox.layers.0"
    assert moved[f"{layer}.attention.query_key_value.weight"].sharding.spec == P("tensor", "fsdp")
    # The row-parallel projection, [embed, mlp] in torch: the residual width
    # takes fsdp and the 4h width the tensor axis (40e6435b's Megatron 2-D).
    assert moved[f"{layer}.mlp.dense_4h_to_h.weight"].sharding.spec == P("fsdp", "tensor")
    assert moved["gpt_neox.embed_in.weight"].sharding.spec == P(("fsdp", "tensor"))


LLAMA = {**TINY, "num_key_value_heads": 2, "tie_word_embeddings": True}


def torch_step(model, tokens, cotangent, stored=torch.float32) -> dict[str, np.ndarray]:
    """transformers' own loss over `tokens` and the gradient of every parameter under the draw's
    `cotangent` (`torch_with_gradients`), rounded to the `stored` dtype a parameter is kept in, as
    float64 arrays. Each parameter enters at float32 (float64 in a float64 model) and is cast to its
    own dtype inside, so a bf16 model's gradients are its own, exactly widened."""
    ids = torch.from_numpy(tokens.astype(np.int64))
    entry = torch.float64 if next(model.parameters()).dtype == torch.float64 else torch.float32
    own = {name: parameter.dtype for name, parameter in model.named_parameters()}
    weights = {name: parameter.detach().to(entry).numpy() for name, parameter in model.named_parameters()}

    def loss(params):
        typed = {name: value.to(own[name]) for name, value in params.items()}
        return torch.func.functional_call(model, typed, (ids,), {"labels": ids}).loss

    value, gradients = torch_with_gradients(loss)(weights, cotangent)
    return {"loss": np.asarray([value], np.float64)} | {
        name: torch.from_numpy(gradient).to(stored).double().numpy() for name, gradient in gradients.items()}


COHERE = {**TINY, "num_key_value_heads": 2}
"""A tiny Cohere: parallel attention and feed-forward under one bias-free layer norm, rotary pairs
interleaved and a scaled head, a type Dew registers no family for and no registered family's
convention computes."""


def saved_cohere(directory):
    """A tiny Cohere saved to `directory`, and the torch model it holds."""
    torch.manual_seed(0)
    model = transformers.CohereForCausalLM(transformers.CohereConfig(**COHERE)).eval()
    model.save_pretrained(directory)
    return model


@pytest.mark.parametrize("family", ["llama", "neox"])
def test_bf16_compute_gradients_are_as_exact_as_torchs_bf16(family, tokens, tmp_path):
    """A bf16 checkpoint computing in bf16: LMObjective's loss and its gradient of every parameter
    are as exact as transformers' bf16 loss and torch autograd's gradient over the same weights,
    each measured from torch in float64 (tests/reference_error.py). A norm weight's and a bias's
    gradient is the sum over the tokens of a broadcast's cotangent, which jax sums in the
    broadcast value's dtype (jax-ml/jax#30310) and torch in fp32; summed in bf16 they sat 2.5-3
    and 3.7-4.7 times torch's distance. torchax lowers gelu, silu, the softmaxes and the layer
    norms into a bf16 rounding a step, where torch rounds each once (`_OPMATH`): the losses sat
    1.5e-4 and 1.7e-4 from float64 against torch's 3.0e-5 and 2.1e-5, and at torch's opmath
    5.4e-5 and 4.1e-5."""
    torch.manual_seed(0)
    if family == "llama":
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**LLAMA))
    else:
        model = transformers.GPTNeoXForCausalLM(transformers.GPTNeoXConfig(**TINY))
    model = model.eval().to(torch.bfloat16)
    model.save_pretrained(tmp_path)
    with pytest.warns(UserWarning):
        loaded = Pretrained.load(tmp_path, fallback="torchax", dtype="bfloat16", param_dtype="bfloat16")

    dew_fn = loss_and_gradients(loaded, model, loaded.variables["params"])

    reference_model = copy.deepcopy(model)

    @as_given
    def reference_fn(ids, cotangent):
        return torch_step(reference_model, ids, cotangent, torch.bfloat16)

    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())

    @as_given
    def truth_fn(ids, cotangent):
        with float64():
            return torch_step(wide, ids, cotangent, torch.float64)

    assert_as_exact(dew_fn, reference_fn, token_draws(tokens), f"torchax bf16 {family} LM step",
                    seeds=BF16_SEEDS, truth_fn=truth_fn)


SLOT_TOKENIZER = Path(__file__).parent / "fixtures" / "hf" / "qwen38-dense-tiny"
"""The tokenizer and chat template a tier-3 slot release ships: the tiny Qwen's, byte-level."""
SLOT_HEAD = 8
SLOT_SEEDS = 128
"""The tier-3 slot release's declared check-1 seeds, sized by `seeds_for` on armada."""
PASS_ROWS = 16
"""The seeds' rows the tier-3 slot release's task scores a pass."""
SLOT_WORDS = ("refund", "late", "order", "broken", "account", "charge", "screen", "login")


def tier3_slot_release(directory):
    """A slot release (`SlotReadout`, its stored head) over a tiny Cohere, a type no registered family
    computes, so its backbone loads as tier 3, with the tiny Qwen's tokenizer and template; the Cohere
    is sized to that vocabulary and its special ids. Its torch model and its stored head."""
    text = json.loads((SLOT_TOKENIZER / "config.json").read_text())["text_config"]
    torch.manual_seed(0)
    sized = {name: text[name] for name in ("vocab_size", "pad_token_id", "bos_token_id", "eos_token_id")}
    model = transformers.CohereForCausalLM(transformers.CohereConfig(**{**COHERE, **sized})).eval()
    model.save_pretrained(directory)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(SLOT_TOKENIZER / name, directory / name)
    (directory / "readout.json").write_text(json.dumps({"readout": "head", "head_dim": SLOT_HEAD,
                                                        "n_slots": len(SLOT_WORDS)}))
    rng, width = np.random.default_rng(0x1657), COHERE["hidden_size"]
    shapes = {"slot": (len(SLOT_WORDS), width), "q.weight": (SLOT_HEAD, width),
              "k.weight": (SLOT_HEAD, width)}
    stored = {name: (rng.standard_normal(shape) * width ** -0.5).astype(np.float32)
              for name, shape in shapes.items()}
    torch.save({name: torch.from_numpy(value) for name, value in stored.items()},
               directory / "readout_head.pt")
    return model, stored


def slot_request(seed):
    """A drawn request body: a state of drawn words, and a choice among two to four drawn words."""
    rng = np.random.default_rng([0x1657, int(seed)])
    state = " ".join(str(word) for word in rng.choice(SLOT_WORDS, int(rng.integers(3, 9))))
    options = [str(word) for word in rng.choice(SLOT_WORDS, int(rng.integers(2, 5)), replace=False)]
    return {"state": state, "questions": {"pick": {"type": "choice", "instructions": "Which one?",
                                                   "criteria": dict.fromkeys(options)}}}


def test_a_slot_release_over_a_tier_3_backbone_scores_and_serves_by_transformers_states(tmp_path):
    """A slot release whose backbone no registered family computes loads it as tier 3 and decides
    over it: each option's score is the release's law (`SlotReadout`: `<slot_i, h> + <q h, k m_i> /
    sqrt(head_dim)`, `h` the answer cue's state, `m_i` the mean over option i's line) over transformers'
    own final states of the row, as exact as transformers' float32 from its float64 twin (check 1), and
    the scoring server answers a request as the task does alone. The task scores the seeds' rows sixteen
    a pass (`DecisionTask.scored`), each row scored as it is alone, as a server packs them: a pass of one
    row computes its whole declared shape, and 128 of them took a minute of the case (ledger 4375). Its
    backbone looped scores through its whole looped forward: a tier-3 source walks no loop in pieces."""
    from dew.decision import Decide, Question
    from dew.inference import ScoringServer

    model, stored = tier3_slot_release(tmp_path)
    with pytest.warns(TransformersTierWarning):
        bundle = Pretrained.load(tmp_path, dtype="float32")
    assert type(bundle.model).__name__ == "TorchCausalLM"
    task = bundle.pipeline()
    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    wide = float64_twin(reference)

    def asked(request):
        return {name: Question.from_wire(wire) for name, wire in request["questions"].items()}

    def row(seed):
        request = slot_request(seed)
        [laid] = task.layout.rows(task.tokenizer, task.specials, request["state"], asked(request))
        return laid

    @functools.cache
    def passed(block: int) -> list[np.ndarray]:
        return task.scored([row(seed) for seed in range(block * PASS_ROWS, (block + 1) * PASS_ROWS)])

    @as_given
    def ours(seed):
        encoded, scores = row(seed), passed(int(seed) // PASS_ROWS)[int(seed) % PASS_ROWS]
        return {"scores": np.asarray(scores[0, :len(encoded.questions[0].options)], np.float64)}

    def theirs(source, dtype):
        def run(seed):
            encoded = row(seed)
            [question] = encoded.questions
            with torch.no_grad():
                out = source(input_ids=torch.tensor([encoded.tokens]), output_hidden_states=True)
            # The last of the hidden states is the final norm's output, the states the head reads.
            states = out.hidden_states[-1][0]
            answer = states[question.readout]
            lines = torch.stack([states[start:end].mean(0) for start, end in question.options])
            head = {name: torch.from_numpy(value).to(dtype) for name, value in stored.items()}
            scores = (head["slot"][:len(question.options)] @ answer
                      + lines @ head["k.weight"].T @ (head["q.weight"] @ answer) / math.sqrt(SLOT_HEAD))
            return {"scores": scores.double().numpy()}
        return as_given(run)

    @as_given
    def truth(seed):
        with float64():
            return theirs(wide, torch.float64)(seed)

    assert_as_exact(ours, theirs(reference, torch.float32), lambda seed: (np.asarray(seed, np.int64),),
                    "tier 3 slot release", seeds=SLOT_SEEDS, truth_fn=truth)

    request = slot_request(0)
    [alone] = task(request["state"], asked(request)).values()
    server = ScoringServer.from_task(*task.scoring())
    answered = server.submit(request)
    server.step()
    served = answered.result()["answers"]["pick"]
    assert served["choice"] == alone.choice
    rounded = [round(float(value), 4) for value in alone.probabilities]
    assert served["probabilities"] == dict(zip(alone.options, rounded, strict=True))
    loop = Loop(2, step_norm=False, layers=(0, 1))
    looped = dataclasses.replace(bundle, model=bundle.model.with_loop(loop)).pipeline()
    assert isinstance(looped, Decide)
    twice = looped.scored([row(seed) for seed in range(PASS_ROWS)])
    assert all(np.isfinite(scores[np.isfinite(once)]).all() and not np.array_equal(scores, once)
               for scores, once in zip(twice, passed(0), strict=True))


def _moving_ropes() -> dict:
    """Cohere's rotary as LongRoPE and as dynamic NTK, each switching past an original context of 8
    positions of a 32-position model: the rope_parameters transformers' rotary recomputes from each
    call's positions (`dynamic_rope_update`)."""
    pairs = COHERE["hidden_size"] // COHERE["num_attention_heads"] // 2
    rng = np.random.default_rng(0x1493)
    return {
        "longrope": {"rope_type": "longrope", "rope_theta": 10000.0, "original_max_position_embeddings": 8,
                     "short_factor": (1 + rng.random(pairs)).tolist(),
                     "long_factor": (2 + 4 * rng.random(pairs)).tolist()},
        "dynamic": {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 3.0},
        # LongRoPE at a stated zero amplitude, which transformers' validator admits.
        "longrope-silent": {"rope_type": "longrope", "rope_theta": 10000.0,
                            "original_max_position_embeddings": 8, "attention_factor": 0.0,
                            "short_factor": (1 + rng.random(pairs)).tolist(),
                            "long_factor": (2 + 4 * rng.random(pairs)).tolist()},
    }


def _moving_model(rope: str):
    fields = {**COHERE, "max_position_embeddings": 8 if rope == "dynamic" else 32,
              "rope_parameters": _moving_ropes()[rope]}
    torch.manual_seed(0)
    return transformers.CohereForCausalLM(transformers.CohereConfig(**fields)).eval()


MOVING_SEEDS = {"longrope documents": 8, "dynamic documents": 8, "longrope-silent documents": 8,
                "longrope steps": 8, "dynamic steps": 8}
"""The functional rotaries' declared check-1 seeds, sized by `seeds_for` on armada."""


@pytest.mark.parametrize("rope", ["longrope", "dynamic"])
def test_a_rotary_that_recomputes_its_tables_decodes_as_transformers_generates(rope, tmp_path):
    """A recomputing rotary decodes through Dew's cache as transformers' own generation runs it: each
    call's new tokens rotate by the tables of the row's furthest token, the cached keys keeping theirs
    (LongRoPE's rebuild past its original context is the sampler's, `cache_rebuild_position`). Two rows
    of unequal prompts, the first left-padded, decode across the original context, every step's logits
    holding check 1 against transformers' incremental forward of each row alone."""
    model = _moving_model(rope)
    model.save_pretrained(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", max_seq_len=16)
    with float64():
        wide = transformers.AutoModelForCausalLM.from_config(model.config, dtype=torch.float64,
                                                             attn_implementation="eager").eval()
        wide.load_state_dict(model.state_dict())
    steps, vocab = 6, model.config.vocab_size

    @jax.jit
    def decoded(variables, prompt, valid, continued):
        cache = loaded.model.apply(variables, prompt.shape[0], method="init_cache", mutable=["cache"])[1]
        logits, state = loaded.model.apply({**variables, **cache}, prompt, decode=True, attention_mask=valid,
                                           mutable=["cache"])
        stepped = [logits[:, -1]]
        for step in range(steps):
            logits, state = loaded.model.apply({**variables, **state}, continued[:, step:step + 1],
                                               decode=True, mutable=["cache"])
            stepped.append(logits[:, 0])
        return jnp.stack(stepped, axis=1)

    def draw(seed):
        rng = np.random.default_rng([0x1495, seed])
        prompt = rng.integers(0, vocab, (2, 6)).astype(np.int32)
        valid = np.ones((2, 6), bool)
        valid[0, :2] = False
        return prompt, valid, rng.integers(0, vocab, (2, steps)).astype(np.int32)

    @as_given
    def ours(prompt, valid, continued):
        return np.asarray(decoded(loaded.variables, prompt, valid, continued), np.float64)

    def theirs(source, precision=contextlib.nullcontext):
        def run(prompt, valid, continued):
            rows = []
            for row in range(2):
                alone = copy.deepcopy(source)
                with precision(), torch.no_grad():
                    first = torch.from_numpy(prompt[row][valid[row]][None]).long()
                    out = alone(input_ids=first, use_cache=True)
                    logits = [out.logits[0, -1]]
                    for step in range(steps):
                        out = alone(input_ids=torch.from_numpy(continued[row, step:step + 1][None]).long(),
                                    past_key_values=out.past_key_values, use_cache=True)
                        logits.append(out.logits[0, -1])
                rows.append(torch.stack(logits).double().numpy())
            return np.stack(rows)
        return as_given(run)

    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    assert_as_exact(ours, theirs(reference), draw, f"{rope} steps", seeds=MOVING_SEEDS[f"{rope} steps"],
                    truth_fn=theirs(wide, float64))


def torch_arm(source, precision=contextlib.nullcontext):
    """`source`'s float64 logits over drawn ids (`as_given`, `torch_logits`) run under `precision`: a
    check-1 reference or truth arm of a torch model."""
    def run(ids):
        with precision():
            return torch_logits(source, ids)
    return as_given(run)


GEMMA3 = {**TINY, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 4,
          "layer_types": ["sliding_attention", "full_attention"], "intermediate_size": 64}
"""A tiny Gemma 3 text decoder of one sliding and one full layer, whose masks and rotary tables differ by
layer."""


COUNTED_SEEDS = 8
"""A counted tier 3 loop against the loop of that many passes: one function in two programs, whose errors
from float64 pair draw by draw, resolved at the fewest seeds (`FEWEST_SEEDS`)."""


def test_a_looped_tier_3_source_trains_at_a_count_each_microbatch_draws(tmp_path):
    """A source taken to tier 3 looping its first layer three passes runs a count a call gives
    (`loop_passes`): its logits at each count are the loop of that many passes', on par (check 1: two
    programs, from transformers' unrolled Llama in float64), each later pass at or past the count skipped,
    as a native loop's counted pass (`looping.counted_branch`, row 13144); its
    later passes run under one scan, the block traced once, so its program is as long at six passes as at
    three; and a trainer drawing each microbatch's count (`Trainer(sampled_passes=)`) steps it at more
    than one count, every loss finite."""
    from dew.training.compiler import DrawingStep
    from dew.training.interval import Interval
    from dew.training.phase_passes import SampledPasses

    torch.manual_seed(0)
    source = transformers.LlamaForCausalLM(transformers.LlamaConfig(**LLAMA))
    source.save_pretrained(tmp_path)
    tensors = source.state_dict()
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    looped = loaded.model.with_loop(Loop(steps=3, layers=(0, 1), step_norm=False))
    # A row a device of the trainer's data axis (a CPU run's eight).
    draw = token_draw(0x13144, LLAMA["vocab_size"], (8, 12))
    (ids,) = draw(0)
    counted = jax.jit(lambda variables, ids, passes: looped.apply(variables, ids, method="logits",
                                                                  loop_passes=passes))

    def unrolled(count: int):
        """transformers' Llama of the loop at `count` passes, its first layer repeated, in float64."""
        layers = (0,) * count + tuple(range(1, LLAMA["num_hidden_layers"]))
        with float64():
            built = transformers.LlamaForCausalLM(transformers.LlamaConfig(
                **{**LLAMA, "num_hidden_layers": len(layers)}))
            weights = {name: value for name, value in tensors.items() if not name.startswith("model.layers.")}
            for index, layer in enumerate(layers):
                prefix = f"model.layers.{layer}."
                weights |= {f"model.layers.{index}.{name.removeprefix(prefix)}": value
                            for name, value in tensors.items() if name.startswith(prefix)}
            built.load_state_dict(weights)
            return built.to(torch.float64).eval()

    # The counted loop and the loop of that many passes are two programs: check 1, from transformers'
    # unrolled Llama in float64.
    for count in (1, 2, 3):
        wide = unrolled(count)

        @as_given
        def truth(ids, wide=wide):
            with float64():
                return torch_logits(wide, ids)

        assert_as_exact(lambda ids, count=count: counted(loaded.variables, ids, jnp.int32(count)),
                        dew_path(lambda ids, count=count: looped.with_passes(count).apply(loaded.variables,
                                                                                          ids)),
                        draw, f"a tier 3 loop counted at {count} passes", seeds=COUNTED_SEEDS, truth_fn=truth)
    # The block traced once under the passes' scan, whatever their count: one program as long at 3 as at 6.
    def equations_at(steps):
        model = looped.with_passes(steps)
        return len(jax.make_jaxpr(lambda variables: model.apply(variables, ids))(loaded.variables).jaxpr.eqns)

    assert equations_at(3) == equations_at(6)
    held = dataclasses.replace(loaded, model=looped)
    trainer = Trainer(LMObjective(held, 11, ema_decay=None), optax.sgd(0.1), key=jax.random.key(0),
                      sampled_passes=SampledPasses(mean=2.0, dispersion=0.5, cap=3))
    state, _, _ = trainer.place()
    batch = {"text": jnp.asarray(ids)}
    step = trainer.compile(state, batch)
    assert isinstance(step, DrawingStep)
    counts, interval = [], Interval(0.0, None, microbatches=0)
    for index in range(6):
        step.drawn(interval, index)
        counts.extend(step.counts)
        state, loss, *_ = step(state, batch)
        assert np.isfinite(float(loss)), (index, counts)
    assert len(set(counts)) > 1, counts


def test_a_looped_source_on_dews_attention_decodes_each_prefix_as_its_repeated_layers_run_it(tmp_path):
    """An unregistered source on Dew's attention (`dew_attention`) looping its first layer (Cohere's, all
    full layers) opens a decode cache whose later pass keeps entries of its own (row 13142), and decodes
    through it: a prompt prefilled whole, then a token a call, each step's logits holding check 1 against
    transformers' decoder of those layers repeated running that prefix whole, its float64 twin's one forward
    the truth; its greedy generation (`TextGeneration`, as a run's preview and a saved run's task draw) is the
    looped forward's argmax at each step. Its loop exits no pass but its last, so a loss weighing each
    pass's exit is refused as it is built, where a native looped decoder's is taken."""
    from test_pass_weights import looped as native_looped

    from dew.inference import TextGeneration
    from dew.objectives.lm import LMObjective
    from dew.sampling import Sampling

    model = saved_cohere(tmp_path)
    with pytest.warns(TransformersTierWarning):
        loaded = Pretrained.load(tmp_path, dtype="float32", max_seq_len=16)
    assert isinstance(loaded, PretrainedFallback) and loaded.model.graph.dew_attention
    looped = loaded.model.with_loop(Loop(steps=2, layers=(0, 1), step_norm=False))
    with pytest.raises(ValueError):
        LMObjective(dataclasses.replace(loaded, model=looped), SEQ, pass_weights="mean")
    # Weights on the last pass alone are its own loss, which reads no earlier exit.
    LMObjective(dataclasses.replace(loaded, model=looped), SEQ, pass_weights=(0.0, 1.0))
    LMObjective(native_looped(), 16, pass_weights="mean")
    state = model.state_dict()

    def repeated(dtype):
        config = transformers.CohereConfig(**{**COHERE, "num_hidden_layers": 3})
        built = transformers.CohereForCausalLM(config)
        weights = {name: value for name, value in state.items() if not name.startswith("model.layers.")}
        for index, layer in enumerate((0, 0, 1)):
            prefix = f"model.layers.{layer}."
            weights |= {f"model.layers.{index}.{name.removeprefix(prefix)}": value
                        for name, value in state.items() if name.startswith(prefix)}
        built.load_state_dict(weights)
        built.set_attn_implementation("eager")
        return built.to(dtype).eval()

    steps, vocab = 4, COHERE["vocab_size"]

    @jax.jit
    def decoded(variables, prompt, continued):
        state = looped.apply(variables, prompt.shape[0], method="init_cache", mutable=["cache"])[1]
        logits, state = looped.apply({**variables, **state}, prompt, decode=True, mutable=["cache"])
        stepped = [logits[:, -1]]
        for step in range(steps):
            logits, state = looped.apply({**variables, **state}, continued[:, step:step + 1], decode=True,
                                         mutable=["cache"])
            stepped.append(logits[:, 0])
        return jnp.stack(stepped, axis=1)

    def draw(seed):
        rng = np.random.default_rng([0x13142, seed])
        return (rng.integers(0, vocab, (2, 6)).astype(np.int32),
                rng.integers(0, vocab, (2, steps)).astype(np.int32))

    def theirs(source, precision=contextlib.nullcontext, *, stepped: bool = True):
        def forward(ids):
            with precision(), torch.no_grad():
                return source(torch.from_numpy(ids).long()).logits.double().numpy()

        def run(prompt, continued):
            ids = np.concatenate([prompt, continued], axis=1)
            if stepped:
                return np.stack([forward(ids[:, :6 + step])[:, -1] for step in range(steps + 1)], axis=1)
            return forward(ids)[:, 5:6 + steps]
        return as_given(run)

    with float64():
        wide = repeated(torch.float64)
    assert_as_exact(as_given(lambda prompt, continued: np.asarray(
        decoded(loaded.variables, prompt, continued), np.float64)), theirs(repeated(torch.float32)), draw,
        "looped tier 3 cached logits", seeds=8, truth_fn=theirs(wide, float64, stepped=False))
    prompt, _ = draw(0)
    task = TextGeneration(looped, loaded.variables, sampling=Sampling(temperature=0.0))
    generated = np.asarray(task(prompt.tolist(), steps, key=0).tokens)
    full = np.asarray(looped.apply(loaded.variables, jnp.asarray(generated)))
    np.testing.assert_array_equal(generated[:, 6:], full[:, 5:-1].argmax(-1))


@attending("reference")
@pytest.mark.parametrize(("family", "order", "loop"), [
    ("llama", (0, 0, 0, 1), Loop(steps=3, layers=(0, 1), step_norm=False)),
    ("gemma3_text", (0, 1, 0, 1), Loop(steps=2, layers=(0, 2), step_norm=False)),
], ids=["llama-one-layer", "gemma3-sliding-and-full"])
def test_a_looped_tier_three_source_runs_its_block_as_a_decoder_repeating_its_layers(tmp_path, family, order,
                                                                                     loop):
    """A source taken to tier 3 looping a block of its layers (`TorchCausalLM.loop`, no step norm): its logits
    over drawn ids hold check 1 against transformers' own decoder of those layers repeated in `order`, each
    the source's, its float64 twin the truth; each repeated layer reads its own masks and rotary tables (a
    Gemma 3 block of a sliding and a full layer). A run's configuration sets the loop
    (`DecoderRunConfig.looped`), the source's parameters its own; a count alone over no loop, a loop stating
    an exit gate, and a release of the looped source (whose config records no loop) are refused."""
    config = LLAMA if family == "llama" else GEMMA3
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(
        transformers.AutoConfig.for_model(family, **config)).eval()
    model.save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", fallback="torchax")
    assert isinstance(loaded, PretrainedFallback)
    # A run's loop (`DecoderRunConfig.looped`): the source's own parameters, none drawn; a run's pass count
    # restates it, and alone, over a source with no loop, is refused.
    from dew.config import DecoderRunConfig

    held = DecoderRunConfig(loop=dataclasses.replace(loop, steps=loop.steps + 1),
                            passes=loop.steps).looped(loaded)
    looped = held.model
    assert looped.loop == loop and held.variables is loaded.variables and not held.fresh
    with pytest.raises(ValueError):
        DecoderRunConfig(passes=2).looped(loaded)
    with pytest.raises(ValueError):
        held.export()
    draw = token_draw(0x13046, config["vocab_size"], (2, 12))
    with pytest.raises(ValueError):
        loaded.model.clone(loop=dataclasses.replace(loop, exit_gate=True)).apply(loaded.variables, *draw(0))
    assert loaded.model.with_passes(loop.steps, loop.layers, exit_gate=True) is None
    forward = jax.jit(looped.apply)
    state = model.state_dict()

    def repeated(dtype):
        stated = {**config, "num_hidden_layers": len(order)}
        if family != "llama":
            stated["layer_types"] = [config["layer_types"][layer] for layer in order]
        built = transformers.AutoModelForCausalLM.from_config(
            transformers.AutoConfig.for_model(family, **stated)).to(dtype).eval()
        weights = {name: value for name, value in state.items() if not name.startswith("model.layers.")}
        for index, layer in enumerate(order):
            prefix = f"model.layers.{layer}."
            weights |= {f"model.layers.{index}.{name.removeprefix(prefix)}": value
                        for name, value in state.items() if name.startswith(prefix)}
        built.load_state_dict(weights)
        built.set_attn_implementation("eager")
        return built

    with float64():
        wide = repeated(torch.float64)
    assert_as_exact(as_given(lambda ids: np.asarray(forward(loaded.variables, ids), np.float64)),
                    torch_arm(repeated(torch.float32)), draw, f"looped tier 3 {family} logits", seeds=8,
                    truth_fn=torch_arm(wide, float64))
