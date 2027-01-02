"""MOBIUS decision releases (`dew.decision.mobius_source`): a media wrapper's language model read alone
beside its codes' readout, its prompt, its recurrence and its temperatures, as the release states them."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from flax.traverse_util import flatten_dict
from model_support import attending
from reference_error import assert_rows_near
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from dew.decision import Choice, Decide, Noul, Score
from dew.decision.calibration import Calibration
from dew.decision.glide_source import GlideSource
from dew.decision.layout import SegmentLayout
from dew.decision.task import Budget
from dew.eval.calibration import softmax

WRAPPER = Path(__file__).resolve().parent / "fixtures" / "hf" / "qwen35-tiny-mm"
CODES = list("ABCDEFGHIJK")
TEMPLATE = ("{%- for message in messages -%}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}"
            "<|im_end|>\n{%- endfor -%}{%- if add_generation_prompt -%}<|im_start|>assistant\n"
            "{%- if enable_thinking is defined and enable_thinking is false -%}<think>\n\n</think>\n\n"
            "{%- endif -%}{%- endif -%}")


def release(directory: Path, decision: dict, wrapper: Path = WRAPPER, tower: str | None = "model.visual."
            ) -> dict[str, int]:
    """A release over a tiny multimodal `wrapper` (its vision tower among its weights, under `tower`; a
    decoder of its own where None) whose tokenizer writes a character a token, its readout's rows drawn, and
    `decision` its sidecar, its codes' ids filled in; the vocabulary back."""
    directory.mkdir(parents=True)
    vocab = {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "\n": 3, "\t": 4}
    vocab |= {chr(code): index for index, code in enumerate(range(32, 127), start=len(vocab))}
    characters = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    characters.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    characters.decoder = decoders.Fuse()
    PreTrainedTokenizerFast(tokenizer_object=characters, unk_token="<unk>", eos_token="<|im_end|>",
                            pad_token="<|im_end|>", additional_special_tokens=["<|im_start|>", "<|im_end|>"],
                            chat_template=TEMPLATE).save_pretrained(directory)
    config = json.loads((wrapper / "config.json").read_text())
    text = config["text_config"] if tower is not None else config
    text["max_position_embeddings"] = 1024
    (directory / "config.json").write_text(json.dumps(config))
    weights = load_file(str(wrapper / "model.safetensors"))
    assert tower is None or any(name.startswith(tower) for name in weights)
    save_file({name: held for name, held in weights.items() if not name.endswith("lm_head.weight")},
              str(directory / "model.safetensors"))
    rows = np.random.default_rng(7).standard_normal((len(CODES), text["hidden_size"]))
    save_file({"readout": (0.25 * rows).astype(np.float32)}, str(directory / "readout.safetensors"))
    ids = "token_ids" if decision["format_id"] == "meteor-code-readout-v1" else "code_token_ids"
    (directory / "decision_config.json").write_text(json.dumps(
        {**decision, "codes": CODES, ids: [vocab[code] for code in CODES]}))
    return vocab


D4 = {"format_id": "d4-code-readout-v1", "layout": "mobius-qwen/1", "mode": "prefix_bidir",
      "question_list": {"most": 2, "beyond": "none"},
      "temperature": {"default": 1.0, "noul": 0.5, "score": 2.0,
                      "choice": {"2": 0.5, "3-4": 1.5, "5-9": 2.0, "10+": 4.0}}}
RECURRENCE = {"scope": "all", "blocks": [[0, 2], [2, 4]], "steps": [0.5, 0.5]}


def served(directory: Path, **budget) -> Decide:
    loaded = Decide.from_pretrained(directory, param_dtype="float32")
    return replace(loaded, layout=replace(loaded.layout, max_len=1024),
                   budget=Budget(tokens=1024, rows=4, options=11, lengths=1, **budget))


@attending("xla")
def test_a_d4_release_reads_its_language_model_alone_under_its_prompt_recurrence_and_temperatures(tmp_path):
    """A `d4-code-readout-v1` release is MOBIUS's alone, no GLiDE's: its wrapper's language model read alone
    (no vision tower in its variables, the tree a lazy read of its backbone holds), its blocks run as a
    damped Euler recurrence that moves its answers, its request's questions listed where there are no more
    than its most, a noul's and a score's options written by their descriptions, each question reading no
    sibling's options, and each answer divided by its kind's temperature for its option count."""
    from dew.interop.pretrained import native_backbone

    release(tmp_path / "looped", {**D4, "recurrence": RECURRENCE})
    release(tmp_path / "plain", D4)
    assert GlideSource.describe(tmp_path / "looped") is None
    task, plain = served(tmp_path / "looped", counts=(1,)), served(tmp_path / "plain", counts=(1,))
    loop = task.model.backbone.loop
    assert (loop.blocks, loop.steps, loop.euler, loop.step_norm) == (((0, 2), (2, 4)), 2, True, False)
    assert plain.model.backbone.loop is None
    backbone = flatten_dict(task.variables["params"]["backbone"])
    assert not any("visual" in part for path in backbone for part in path)
    # Read lazily, its tensors as stored (no projection packed), its modules the loaded backbone's.
    _, lazy = native_backbone(tmp_path / "plain", param_dtype="float32")
    loaded = flatten_dict(plain.variables["params"]["backbone"])
    assert {path[0] for path in flatten_dict(lazy["params"])} == {path[0] for path in loaded}

    state = {"service": "auth", "status": "degraded"}
    noul, score = Noul("Is auth degraded?"), Score("Rate severity.", ["low", "medium", "high"])
    owner = Choice("Pick owner.", {"ops": "Operations", "sec": "Security", "net": "Network"})
    [listed] = task.layout.rows(task.tokenizer, task.specials, state, {"a": noul, "b": score})
    text = task.tokenizer.decode(listed.tokens)
    assert "Questions in this request:\n1. Is auth degraded?\n2. Rate severity.\n\nState:\n" in text
    assert "A: No / false\nB: Yes / true" in text and "A: low\nB: medium\nC: high" in text
    [unlisted] = task.layout.rows(task.tokenizer, task.specials, state, {"a": noul, "b": score, "c": owner})
    assert "Questions in this request:" not in task.tokenizer.decode(unlisted.tokens)

    retry = np.asarray(task(state, {"a": owner, "b": Choice("Pick action.", ["retry", "drop"])})["a"]
                       .probabilities, np.float64)
    other = task(state, {"a": owner, "b": Choice("Pick action.", ["page", "escalate", "hold"])})["a"]
    assert_rows_near(retry[None], np.asarray(other.probabilities, np.float64)[None], "sibling", scaled=1e-5)
    assert np.any(retry != np.asarray(plain(state, {"a": owner})["a"].probabilities, np.float64))

    asked = {"n": noul, "s": score, "c2": Choice("Pick lane.", ["fast", "slow"]), "c3": owner,
             "c5": Choice("Pick region.", [f"r{at}" for at in range(5)]),
             "c10": Choice("Pick shard.", [f"s{at}" for at in range(10)])}
    raw, calibrated = replace(task, calibration=Calibration())(state, asked), task(state, asked)
    for key, temperature in {"n": 0.5, "s": 2.0, "c2": 0.5, "c3": 1.5, "c5": 2.0, "c10": 4.0}.items():
        held = np.log(np.clip(np.asarray(raw[key].probabilities, np.float64), 1e-30, 1.0))
        assert_rows_near(np.asarray(calibrated[key].probabilities, np.float64)[None],
                         softmax(held, temperature)[None], key, scaled=1e-5)


METEOR = {"format_version": 1, "format_id": "meteor-code-readout-v1", "prompt": "meteor", "temperature": 1.25,
          "attention_mode": "noncausal_full_attention", "pooling": "last"}


@attending("xla")
def test_a_meteor_release_reads_each_question_whole_and_refuses_adapters_beside_it(tmp_path):
    """A `meteor-code-readout-v1` release reads each question a row of its own, the row whole both ways,
    under its one temperature, no question list; an `ia3.safetensors` beside it is refused, not read."""
    meteor = tmp_path / "meteor"
    release(meteor, METEOR)
    assert GlideSource.describe(meteor) is None
    task = served(meteor, counts=(2,))
    assert isinstance(task.layout, SegmentLayout)
    assert (task.layout.split, task.layout.shared_state, task.model.backbone.loop) == ("whole", None, None)
    assert task.calibration.temperatures.of("choice", 3) == 1.25
    state, asked = {"host": "web-01"}, {"a": Choice("Pick team.", ["ops", "sec", "net"]), "b": Noul("Now?")}
    rows = task.layout.rows(task.tokenizer, task.specials, state, asked)
    assert len(rows) == 2 and "Questions in this request:" not in task.tokenizer.decode(rows[0].tokens)
    answers = task(state, asked)
    assert len(answers["a"].probabilities) == 3 and 0.0 <= answers["b"].noul <= 1.0
    save_file({"scale": np.ones((4,), np.float32)}, str(meteor / "ia3.safetensors"))
    with pytest.raises(ValueError):
        served(meteor)


HUB_LOAD = """import sys

from dew.decision import Decide

try:
    Decide.from_pretrained(sys.argv[1], param_dtype="float32")
except ValueError:
    print("refused")
"""


def test_a_release_on_the_hub_carrying_adapters_is_refused_before_any_of_its_weights_is_fetched(tmp_path):
    """A release on the Hub whose `ia3.safetensors` its metadata snapshot does not fetch is refused as its
    commit lists it, before any of its weights is fetched, not loaded without its adapters."""
    import subprocess
    import sys

    from local_hub import LocalHub, hub_environment

    meteor = tmp_path / "meteor"
    release(meteor, METEOR)
    save_file({"scale": np.ones((4,), np.float32)}, str(meteor / "ia3.safetensors"))
    with LocalHub({"local/meteor": {path.name: path for path in meteor.iterdir() if path.is_file()}}) as hub:
        ran = subprocess.run([sys.executable, "-c", HUB_LOAD, "local/meteor"], capture_output=True, text=True,
                             env=hub_environment(hub, tmp_path), check=False, timeout=600)
    assert ran.returncode == 0, ran.stderr[-3000:]
    assert ran.stdout.split()[-1:] == ["refused"]
    assert not any(request.sent for request in hub.served if (request.file or "").endswith(".safetensors"))


@attending("xla")
@pytest.mark.parametrize(("source", "tower"), [("kimi-k25-tiny", "vision_tower."), ("qwen35-tiny", None)],
                         ids=["a bundle taken text only", "a decoder stating a depth"])
def test_a_readout_release_is_read_lazily_as_its_text_decoder_at_no_depth_and_streamed(tmp_path, source,
                                                                                       tower):
    """A MOBIUS release is read one tensor at a time as the text decoder its native component resolves to
    (`native_backbone`), at the prediction depths the component keeps, none
    (`NativeComponent.prediction_depths`), taken text_only or not: over a media bundle its family reads whole
    (Kimi K2.5's), the route `_component_route` gave, not the media wrapper its config names, no tower among
    its variables; over a decoder of its own stating a depth, its config and tensors none of it. Its layers
    streamed from disk (`SafetensorsBanks.stream`) score as the resident ones."""
    import jax
    import jax.numpy as jnp

    from dew.inference.banks import HeldBanks, SafetensorsBanks
    from dew.interop.hf_decoders import translate_config
    from dew.interop.pretrained import native_backbone
    from dew.interop.streaming import SourceLeaf
    from dew.registry import models
    from dew.training import Layout, MeshSpec

    directory = tmp_path / "release"
    release(directory, D4, wrapper=WRAPPER.parent / source, tower=tower)
    if tower is None:
        # A depth its config states and its weights hold, which the readout's decoder keeps none of.
        stated = json.loads((directory / "config.json").read_text())
        (directory / "config.json").write_text(json.dumps({**stated, "mtp_num_hidden_layers": 1}))
        weights = load_file(str(directory / "model.safetensors"))
        save_file({**weights, "mtp.fc.weight": np.zeros((64, 128), np.float32)},
                  str(directory / "model.safetensors"))
    config, lazy = native_backbone(directory, param_dtype="float32")
    assert not any("vision" in str(part) for path in flatten_dict(lazy["params"]) for part in path)
    model = models.build("causal_transformer", {**translate_config(config), "dtype": "float32",
                                                "bank_layers": 1})
    mesh, layout = MeshSpec().build([jax.devices()[0]]), Layout(min_shard=1, tolerance=1.0)
    held = jax.tree.map(lambda leaf: leaf.read() if isinstance(leaf, SourceLeaf) else np.asarray(leaf), lazy)
    resident = HeldBanks(held).place(model, mesh=mesh, layout=layout)
    tokens = jnp.asarray(np.arange(8, dtype=np.int32)[None] % 64)
    with SafetensorsBanks(directory, param_dtype="float32") as source:
        streamed = source.stream(model, mesh=mesh, layout=layout)
        assert_rows_near(np.asarray(model.apply(streamed, tokens))[0],
                         np.asarray(model.apply(resident, tokens))[0], "streamed", scaled=1e-5)


def test_a_component_taken_text_only_that_wraps_no_language_model_is_refused():
    """A release's native component taken text_only whose config is a decoder of its own, no media wrapper,
    is refused, not read whole; a media bundle its family reads whole (Kimi K2.5's) routes its text
    decoder."""
    from dew.interop.composite import NativeComponent
    from dew.interop.pretrained import _component_route
    from dew.interop.routes import DecoderRoute

    decoder = json.loads((WRAPPER / "config.json").read_text())["text_config"]
    with pytest.raises(ValueError):
        _component_route(NativeComponent(decoder, text_only=True), "decoder", remote=None, pinned=None,
                         overrides=None)
    bundle = json.loads((WRAPPER.parent / "kimi-k25-tiny" / "config.json").read_text())
    routed = _component_route(NativeComponent(bundle, text_only=True), "bundle", remote=None, pinned=None,
                              overrides=None)
    assert isinstance(routed.route, DecoderRoute) and routed.language is None
