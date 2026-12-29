"""The residual-read loop checkpoint extension (`dew.interop.loop_release`): a decoder whose loop reads its
layers' residuals by time released as its family's checkpoint plus its loop, read back as the looped
decoder, and pushed whole by a weight push."""

import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from flax.traverse_util import flatten_dict, unflatten_dict

from dew.interop import Pretrained, loop_release
from dew.interop.sources import load_shards
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import PassReads, ResidualReads, TimeReads

FIXTURE = Path(__file__).parent / "fixtures" / "hf" / "qwen3-moe-tiny"

READS = ResidualReads(1, TimeReads(3, anchor_shift=True), previous_weight=0.25, adapter_rank=2,
                      memory_lanes=1, identity_keys=True, core_read=True, scaled=False)
"""Residual reads the extension states, each of its optional parameters held: adapters, a memory lane, keys,
a core read and the anchor shift."""


def _looped(source: Pretrained, reads=READS, **loop) -> Pretrained:
    """`source` looping its layers after the first (or the `layers` given) three times under `reads`, each
    later pass's routers keeping their own change, every loop parameter drawn and moved off its draw."""
    loop.setdefault("layers", (1, source.model.num_layers))
    model = source.model.clone(loop=Loop(3, step_norm=False, rule=reads, router_deltas=True, **loop))
    looped = source.with_model(model, key=3)
    params = flatten_dict(dict(looped.variables["params"]))
    rng = np.random.default_rng(7)
    moved = {path: (jnp.asarray(rng.normal(scale=0.05, size=np.shape(leaf)), jnp.asarray(leaf).dtype)
                    if loop_release.own(path) else leaf) for path, leaf in params.items()}
    return dataclasses.replace(looped, variables={**looped.variables, "params": unflatten_dict(moved)})


def test_a_residual_read_loop_saves_loads_back_and_pushes_whole(tmp_path):
    """A loaded decoder looped by residual reads saves as its family's release plus its loop (its section in
    the config, its own parameters in float32 beside the decoder's weights); the release loads back as the
    looped decoder, which exports the saved tensors byte for byte and scores as the decoder that saved it,
    and a weight push's publication (`NCCLPush`'s, `SafetensorsReload`'s) holds every one of the loop's
    tensors as saved, whether it serves float32 or its default bfloat16, which rounds none of the loop's
    drawn float32 weights before the release writes them in float32 (row 19901)."""
    from dew.inference.rollouts import _published

    looped = _looped(Pretrained.load(FIXTURE, dtype="float32"))
    looped.save(tmp_path / "release")
    saved = load_shards(tmp_path / "release")
    own = loop_release.loop_tensors(saved, "model.")
    assert any(name.endswith(".mlp.gate.pass_delta") for name in own)
    assert any(name.startswith("model.loop_read_") for name in own)
    assert all(np.asarray(saved[name]).dtype == np.float32 for name in own)

    loaded = Pretrained.load(tmp_path / "release", dtype="float32")
    assert loaded.model.loop == looped.model.loop
    exported = loaded.export()
    assert set(exported) == set(saved)
    for name, tensor in saved.items():
        np.testing.assert_array_equal(np.asarray(exported[name]).view(np.uint8),
                                      np.asarray(tensor).view(np.uint8), err_msg=name)

    ids = jnp.asarray(np.random.default_rng(0).integers(0, looped.model.vocab_size, (2, 9)), jnp.int32)
    np.testing.assert_array_equal(np.asarray(loaded.model.apply(loaded.variables, ids)),
                                  np.asarray(looped.model.apply(looped.variables, ids)))

    from test_contracts_loops import assert_distilled_logits
    from test_rl_methods import varying

    from dew.nn.progress import END
    from dew.objectives.rl import GRPOObjective, pack

    batch = pack(varying(0), width=9, rows=2)
    objective = GRPOObjective(loaded, 8, oprd_lambda=0.1, oprd_top_k=4)
    assert_distilled_logits(objective, objective, loaded.variables, loaded.variables, batch, END)

    for served in (jnp.float32, jnp.bfloat16):
        pushed = _published(looped, looped.variables, jnp.dtype(served)).export()
        for name in own:
            np.testing.assert_array_equal(np.asarray(pushed[name]).view(np.uint8),
                                          np.asarray(saved[name]).view(np.uint8), err_msg=f"{served} {name}")

    # A release missing one of its loop's tensors is refused as it loads, not at its first call.
    from safetensors.numpy import save_file

    lacking = tmp_path / "lacking"
    lacking.mkdir()
    (lacking / "config.json").write_text((tmp_path / "release" / "config.json").read_text())
    dropped = sorted(own)[0]
    save_file({name: np.asarray(tensor) for name, tensor in saved.items() if name != dropped},
              str(lacking / "model.safetensors"))
    with pytest.raises(ValueError):
        Pretrained.load(lacking, dtype="float32")

    # A section stating no router change beside the router changes it holds is refused, not kept unused.
    import json
    import shutil

    # So is a section stating an option changing what the loop computes that the extension reads none of.
    for name, edit in (("stale", {"router_deltas": False}), ("unread", {"exit_threshold": 0.9})):
        edited = tmp_path / name
        shutil.copytree(tmp_path / "release", edited)
        config = json.loads((edited / "config.json").read_text())
        config[loop_release.SECTION] = {**config[loop_release.SECTION], **edit}
        (edited / "config.json").write_text(json.dumps(config))
        with pytest.raises(ValueError):
            Pretrained.load(edited, dtype="float32")


def test_a_whole_stack_residual_read_loop_saves_and_loads_back(tmp_path):
    """A loop over the whole stack, stating no block of its own, saves its section as the stack resolves it
    and loads back as the loop it is, scoring as the decoder that saved it."""
    looped = _looped(Pretrained.load(FIXTURE, dtype="float32"), layers=None)
    looped.save(tmp_path / "release")
    loaded = Pretrained.load(tmp_path / "release", dtype="float32")
    layers = looped.model.num_layers
    assert loaded.model.loop.span(layers) == looped.model.loop.span(layers) == (0, layers)
    ids = jnp.asarray(np.random.default_rng(0).integers(0, looped.model.vocab_size, (2, 9)), jnp.int32)
    np.testing.assert_array_equal(np.asarray(loaded.model.apply(loaded.variables, ids)),
                                  np.asarray(looped.model.apply(looped.variables, ids)))


@pytest.mark.parametrize(("lost", "reads", "loop"), [
    ("loop.rule.step_gate", dataclasses.replace(READS, step_gate=True), {}),
    ("loop.rule.sublayers", dataclasses.replace(READS, sublayers=True), {}),
    ("loop.rule.differential_attention", dataclasses.replace(READS, differential_attention=True), {}),
    ("loop.rule.memory_lanes", dataclasses.replace(READS, memory_lanes=2), {}),
    ("loop.rule.read_at", dataclasses.replace(READS, read_at=PassReads(3)), {}),
    ("loop.exit_gate", READS, {"exit_gate": True}),
    ("loop.horizon", READS, {"sampler": "spread", "horizon": 5}),
], ids=["step_gate", "sublayers", "differential_attention", "memory_lanes", "by_pass", "exit_gate",
        "horizon"])
def test_a_loop_its_section_cannot_state_is_refused_naming_what_it_would_lose(lost, reads, loop):
    """A residual-read loop the extension's section cannot state (a step gate, sublayer or differential
    reads, more than the one memory lane its reader holds, reads by pass, or any other field its later
    passes compute by) is refused at export, before a weight converts, the field it would lose named
    (`loop_release.unstated`)."""
    looped = _looped(Pretrained.load(FIXTURE, dtype="float32"), reads, **loop)
    assert lost in loop_release.unstated(looped.model)
    with pytest.raises(ValueError):
        looped.export()


def test_an_adapter_over_a_wrappers_looped_language_model_trains_the_loops_own_leaves():
    """An adapter over a media wrapper whose language model runs a loop its checkpoint holds none of
    (`LoRA.trained`): `loop_transition` names the pass transition's leaves under the wrapper's language
    model (`params/language_model/loop_transition`), each trained whole under its whole path, as an
    adapter over the language model alone trains its own."""
    from dew.lora import LoRA

    source = Pretrained.load(Path(__file__).parent / "fixtures" / "hf" / "qwen35-tiny-mm", dtype="float32")
    language = source.model.language_model
    reads = dataclasses.replace(READS, adapter_rank=0, pass_transition=True)
    looped = source.with_model(source.model.clone(language_model=language.clone(
        loop=Loop(3, step_norm=False, layers=(1, language.num_layers), rule=reads))), key=3)
    adapted = looped.adapt(LoRA(rank=2, modules=("q_proj",), trained=("loop_transition",)), key=0)
    held = {("params", *path) for path in flatten_dict(dict(looped.variables["params"]))
            if path[:2] == ("language_model", "loop_transition")}
    assert held, flatten_dict(dict(looped.variables["params"])).keys()
    assert {path for layout in adapted.adapter.trained.values() for path in layout.paths} == held


def test_a_wrappers_loop_loads_back_with_its_language_model_read_alone(tmp_path):
    """A media wrapper whose language model loops by residual reads saves its loop under the language model's
    prefix (`model.language_model.`); a load of the language model alone (`text_only`) reads it under the
    text family's names, the loop and its own parameters as saved, every unexpected loop leaf refused."""
    fixture = Path(__file__).parent / "fixtures" / "hf" / "qwen35-tiny-mm"
    source = Pretrained.load(fixture, dtype="float32")
    language = source.model.language_model
    looped_language = language.clone(loop=Loop(3, step_norm=False, layers=(1, language.num_layers),
                                               rule=dataclasses.replace(READS, adapter_rank=0)))
    from dew.interop import PretrainedDecoder
    from dew.interop.layouts import SourceLayout, source_layout

    looped = source.with_model(source.model.clone(language_model=looped_language), key=3)
    release = PretrainedDecoder.from_model(looped.model, looped.variables)
    release.save(tmp_path / "release")
    saved = load_shards(tmp_path / "release")
    own = loop_release.loop_tensors(saved, "model.language_model.")
    assert own
    layout = source_layout(looped.model)
    assert isinstance(layout, SourceLayout)
    direct = layout.tensors(looped.variables)
    assert set(saved) == set(direct)
    for name in own:
        np.testing.assert_array_equal(saved[name], direct[name], err_msg=name)
    wrapped = Pretrained.load(tmp_path / "release", param_dtype="bfloat16")
    text = Pretrained.load(tmp_path / "release", dtype="float32", text_only=True)
    assert text.model.loop == looped_language.loop
    want = flatten_dict(dict(looped.variables["params"]["language_model"]))
    for params in (text.variables["params"], wrapped.variables["params"]["language_model"]):
        got = flatten_dict(dict(params))
        for path, leaf in want.items():
            if loop_release.own(path):
                np.testing.assert_array_equal(np.asarray(got[path]), np.asarray(leaf), strict=True,
                                              err_msg=str(path))
