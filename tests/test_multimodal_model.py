"""Native processor, model, objective and checkpoint parity on tiny sources.

The reference is the actual Transformers 5.16.1 processor and conditional
model per family, written by tools/multimodal_reference.py without downloads
one row of the batch encoding at a time. Gemma3 carries the Trainer and
mutation coverage; Gemma4, Qwen3.5, Llama4 and Gemma3n (images and audio)
run the same processor, forward, backward, export and cached generation
path, and the two audio-only fixtures pin waveform conditioning. Unequal
image counts and left padding exercise per-row conditioning and cache
addressing.
"""

import dataclasses
import datetime
import enum
import functools
import json
from collections.abc import Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from float64_terms import float32_values, float64_terms
from interop_support import assert_restores
from model_support import attending, moved_apart
from multimodal_families import (
    DRAWN,
    FAMILIES,
    LEARNING_RATE,
    OUTPUTS,
    TEXT_IDS,
    TEXT_LENGTHS,
    TEXT_OUTPUTS,
    text_rows,
)
from one_draw import assert_as_exact_as_the_reference
from recorded_runs import assert_arms_as_recorded
from reference_error import GateFailure, Inconclusive, as_given, assert_as_exact, dew_path, widened
from safetensors.numpy import load_file

from dew._records import JSON
from dew.batch import VALIDITY_FIELD
from dew.checkpoints import Checkpoints
from dew.data.dataset import Loader
from dew.interop.pretrained import Pretrained
from dew.nn.inputs import ModelInputs
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective
from dew.registry import ModelConfig
from dew.sampling.text import Sampling
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

FIXTURE = Path(__file__).parent / "fixtures" / "hf" / "gemma3-native-tiny"


@pytest.fixture(scope="module")
@attending("reference")
def source():
    loaded = Pretrained.load(FIXTURE, dtype="float32")
    images = np.load(FIXTURE / "raw_images.npy")
    prompts = json.loads((FIXTURE / "prompts.json").read_text())
    assert loaded.processor is not None
    inputs = loaded.processor(prompts, images=[[images[0]], [images[1], images[2]]])
    return loaded, inputs


@attending("reference")
def test_trainer_update_exports_and_reloads_the_complete_model(source, tmp_path):
    """One real Trainer update is the all-parameter SGD step the drawn site holds to the reference's
    (`multimodal-gemma3`): its logits after the step on par with the step's own (`_stepped`, `_trained`)
    over drawn pixels by check 1, the step in float64 the truth; and the trained model exports and reloads
    to the bit."""
    loaded, inputs = source
    objective = LMObjective(loaded, inputs.tokens.shape[1] - 1,
                            ema_decay=None, pad_id=0)
    rows = 2 * jax.device_count()
    training_inputs = inputs.take_rows(jnp.arange(rows) % 2)
    data = Loader(
        train=lambda partition: iter([{"text": training_inputs}]), val=None, records=rows, batch=rows
    )
    trainer = Trainer(objective, optax.sgd(LEARNING_RATE), key=jax.random.key(3),
                      mesh=MeshSpec(), advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)))
    state = trainer.fit(data, steps=1, log_every=1)
    logits = _logits(loaded.model)
    output = logits(state.variables, inputs)
    valid = np.asarray(inputs.token_fields["attention_mask"])
    assert_trainer_takes_the_plain_step(loaded, inputs, trainer, state, logits)
    # The step moved Dew's own logits: an update is a structural change, exact inequality says enough.
    untrained = logits(loaded.variables, inputs)
    assert not np.array_equal(np.asarray(output)[valid], np.asarray(untrained)[valid])
    loaded.save(tmp_path, variables=state.variables)
    reloaded = Pretrained.load(tmp_path, dtype="float32")
    assert_restores(loaded.model, state.variables, reloaded)
    assert reloaded.processor is not None
    assert loaded.processor is not None
    assert reloaded.processor.decode(inputs.tokens) == loaded.processor.decode(inputs.tokens)


@attending("reference")
def test_a_multimodal_run_whose_search_climbed_its_decoder_resumes_and_at_no_other_computation(
        source, tmp_path, monkeypatch):
    """A multimodal run whose devices hold its step only with its decoder's layers recomputed, which its fit
    search climbs to, resumes from its own checkpoint: the resume read the decoder's remat, a field of its
    wrapper's `language_model`, as another computation and refused every such run (row 21096). A decoder
    computing otherwise, its norms' epsilon another, is still refused. The run's config and an average of
    runs compare the two alike, by their records and by their fields."""
    from affine_run import Replaying
    from test_plan import LIMIT, free

    from dew._computing import computing_differences
    from dew.nn.backbones.decoder_block import REMAT_POLICIES

    loaded, inputs = source
    rows = 2 * jax.device_count()
    batch = {"text": inputs.take_rows(jnp.arange(rows) % 2)}
    data = Loader(lambda partition: Replaying(lambda position: batch), None, None, rows)

    def run(name: str, model, steps: int, room: int = LIMIT, **resuming):
        free(monkeypatch, room)
        objective = LMObjective(loaded.with_model(model, key=0), inputs.tokens.shape[1] - 1,
                                ema_decay=None, pad_id=0)
        trainer = Trainer(objective, optax.sgd(LEARNING_RATE), key=jax.random.key(3), mesh=MeshSpec(),
                          split=1, advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)),
                          checkpoints=Checkpoints(str(tmp_path / name)))
        return trainer.fit(data, steps=steps, checkpoint_every=1, **resuming), trainer.plan

    recomputing = loaded.model.with_remat(REMAT_POLICIES["full"])
    another = loaded.model.clone(language_model=loaded.model.language_model.clone(norm_eps=1e-3))
    whole, least = (LIMIT - run(name, model, 1)[1]["probes"][0]["headroom"]
                    for name, model in (("whole", loaded.model), ("least", recomputing)))
    assert least < whole
    _, plan = run("climbed", loaded.model, 1, (least + whole) // 2)
    assert not plan["probes"][0]["fits"] and plan["remat"] is not None, plan
    with pytest.raises(ValueError):
        run("climbed", another, 2, resume="require")
    assert int(run("climbed", loaded.model, 2, resume="require")[0].step) == 2
    saved = ModelConfig.from_model(recomputing)
    for model, differing in ((loaded.model, set()), (another, {"language_model"})):
        held = ModelConfig.from_model(model)
        for ours, theirs in ((saved.arguments, held.arguments), (saved.field_records, held.field_records)):
            assert computing_differences(held.member, ours, theirs).keys() == differing


_MADE: list[str] = []
"""Each default of `_Labelled` made (`_made_labels`)."""


def _made_labels() -> dict[str, str]:
    """`_Labelled.labels`' default, its making counted."""
    _MADE.append("labels")
    return {}


class _Named[V](dict[str, V]):
    """A mapping class generic in its entries alone, its keys its base's."""


@dataclasses.dataclass(frozen=True)
class _Labelled:
    """A model's settings holding mappings its fields declare as data, by a generic, a bare class, a union
    with one or a class of its own generic in its entries alone, one whose default `_MADE` counts, and a field
    marked with an array (a dataclass field's metadata holds any value)."""

    labels: Mapping[str, str] = dataclasses.field(default_factory=_made_labels)
    names: dict = dataclasses.field(default_factory=dict)
    tags: dict | str = ""
    widths: _Named[int] = dataclasses.field(default_factory=_Named)
    width: int = dataclasses.field(default=2, metadata={"coordinates": np.array([0, 1])})


def test_two_models_compare_a_mapping_their_field_declares_data_as_data_and_make_no_default():
    """Two models' fields compare as their fields declare them (`registry.record_read`): a mapping a field
    declares as data, naming a class as a label may (`{"class": "positive"}`), is that data, compared whole
    and never imported as a class (row 21109), and no field's default is made to compare them (row 21111)."""
    from dew._computing import computing_differences

    _MADE.clear()
    ours = {"labels": {"class": "positive"}, "names": {"class": "positive"}, "tags": {"class": "positive"},
            "widths": {"width": 4}, "width": 2}
    assert computing_differences(_Labelled, ours, dict(ours)) == {}
    for name in ("labels", "names", "tags"):
        assert computing_differences(_Labelled, ours, {**ours, name: {"class": "negative"}}).keys() == {name}
    assert computing_differences(_Labelled, ours, {**ours, "widths": {"width": 8}}).keys() == {"widths"}
    assert _MADE == []


@dataclasses.dataclass(frozen=True)
class _Listed:
    """A record holding a mapping or a bare list, a union of data alone."""

    held: Mapping[str, JSON] | list


class _Mode(enum.Enum):
    FAST = "fast"


@dataclasses.dataclass(frozen=True)
class _Moded:
    """A record holding a mapping or an enum's member, which it records as its value."""

    held: Mapping[str, JSON] | _Mode


@dataclasses.dataclass(frozen=True)
class _Timed:
    """A record holding a mapping or a duration, which it records as its text."""

    held: Mapping[str, JSON] | datetime.timedelta


def test_a_mapping_a_union_of_data_declares_reads_back_as_written_whatever_member_it_spells():
    """A choice's criteria, a union of data alone (`Mapping[str, JSON] | Sequence[str]`), holds a mapping
    that spells a shared module's reference or a function's record, which reads back as the data it is and
    compares as data (row 21128: it was read as a reference to a module none shared, and raised), and a
    model's fields' schema makes no default (`dew._members.member_schema`, which the flags read the defaults
    of, made, `member_fields`; row 21129)."""
    from flax import linen as nn

    from dew._computing import computing_differences
    from dew.decision.questions import Choice
    from dew.registry import from_record, record_read, to_record

    for criteria in ({"shared": 1}, {"share": 1, "class": "dew.nn:Dense"}, {"function": "os:getcwd"}):
        choice = Choice("Pick access", criteria)
        record = to_record(choice, Choice)
        assert from_record(Choice, record) == choice, record
        assert computing_differences(Choice, {"criteria": criteria}, {"criteria": dict(criteria)}) == {}
        for held in (_Listed(criteria), _Moded(criteria), _Timed(criteria)):
            assert from_record(type(held), to_record(held, type(held))) == held
    # A union admitting a member reads its spelling as the member, as before.
    assert record_read(nn.Module | Mapping[str, int], {"shared": 1}).how == "shared"
    from dew._members import member_fields, member_schema

    _MADE.clear()
    assert list(member_schema(_Labelled)) == ["labels", "names", "tags", "widths", "width"] and _MADE == []
    assert [name for name, *_ in member_fields(_Labelled)] == list(member_schema(_Labelled)) and _MADE


def test_a_scalar_a_union_holds_beside_data_reads_back_as_its_one_member_a_record_holds_as_itself():
    """A union of data and one member a record holds as itself, an enum's member (its value) or a duration
    (its text), reads a scalar back as that member (row 21177: `Mode.FAST` read back as `"fast"`, a
    duration as its text); a union of two such members keeps the text as written, which either spells, and
    a literal of a union is read as written beside its scalar member (a loop's `remat="auto"` and
    `gathered="sharded"` beside their `bool`)."""
    from dew.nn.backbones.decoder_stack import Loop
    from dew.registry import from_record, to_record

    loops = (Loop(2, layers=(0, 1), remat="auto", gathered="sharded"), Loop(2, layers=(0, 1), remat=True))
    for held in (_Moded(_Mode.FAST), _Timed(datetime.timedelta(minutes=5)), _Spelled("fast"), *loops):
        assert from_record(type(held), to_record(held, type(held))) == held, to_record(held, type(held))


@dataclasses.dataclass(frozen=True)
class _Spelled:
    """A record holding a text or an enum's member, both spelled by the one text."""

    held: str | _Mode


def test_a_factorys_scalar_argument_reads_as_the_member_its_parameter_declares():
    """A record of a factory function reads each scalar argument as its parameter's annotation reads it, as a
    field's own does: a union of data and an enum, the enum's member by its value; an enum or a duration
    declared alone, optional or not, the member (row 21204: a function's text was passed as written but where
    it declared a duration, `"fast"` handed to a `Mapping[str, JSON] | Mode` parameter as the text), a flag a
    boolean enum's member where its parameter declares one (row 21220: a flag was passed as written whatever
    its parameter declared). A union of two members either spells keeps it as written, a flag a plain `bool`
    parameter's."""
    from dew._records import recorded_duration
    from dew.registry import from_record

    five = datetime.timedelta(minutes=5)
    made = {"_moded_by": (_Moded, "fast", _Mode.FAST), "_mode_by": (_Moded, "fast", _Mode.FAST),
            "_timed_by": (_Timed, recorded_duration(five), five),
            "_spelled_by": (_Spelled, "fast", "fast"), "_switched_by": (_Switched, True, _Switch.ON),
            "_flagged_by": (_Switched, True, True), "_either_by": (_Switched, False, False)}
    for factory, (built, argument, held) in made.items():
        record = {"class": f"{__name__}:{factory}", "fields": {"held": argument}}
        assert from_record(built, record) == built(held), (factory, from_record(built, record))


class _Switch(enum.Enum):
    ON = True
    OFF = False


@dataclasses.dataclass(frozen=True)
class _Switched:
    """A record holding a mapping, a flag or a boolean enum's member, which it records as its flag."""

    held: Mapping[str, JSON] | bool | _Switch


def _switched_by(held: Mapping[str, JSON] | _Switch) -> _Switched:
    return _Switched(held)


def _flagged_by(held: bool) -> _Switched:
    return _Switched(held)


def _either_by(held: bool | _Switch) -> _Switched:
    return _Switched(held)


def _moded_by(held: Mapping[str, JSON] | _Mode) -> _Moded:
    return _Moded(held)


def _mode_by(held: _Mode | None = None) -> _Moded:
    return _Moded(held)


def _timed_by(held: datetime.timedelta) -> _Timed:
    return _Timed(held)


def _spelled_by(held: str | _Mode) -> _Spelled:
    return _Spelled(held)


def _logits(model):
    """`model`'s logits over a `ModelInputs` from its variables, compiled whole: applied op by op, each of a
    multimodal forward's operations compiled on its own, about 1,400 of them (row 8943)."""
    return jax.jit(lambda variables, given: model.apply(variables, given.tokens, **given.kwargs()))


TRAINER_STEP_SEEDS = 8
"""The trainer's step against the plain step's declared draws (check 1), sized by `seeds_for` on armada."""


def assert_trainer_takes_the_plain_step(loaded, inputs, trainer, fitted, logits) -> None:
    """`fitted`, the state `trainer.fit` returned after one step over `inputs`' rows, is its compiled step's
    (`Trainer.compile`) from its first state, to the bit; and that step is on par with the plain SGD step
    (`_stepped`, `_trained`) by check 1 over drawn pixels near the source draw's: the logits after each step
    at every valid slot (`logits`, `_logits`), the plain step in float64 the truth. The trainer takes
    `inputs`' rows each repeated to its batch, which leaves the step's mean loss and so its gradient the
    same."""
    rows = 2 * jax.device_count()
    valid = jnp.asarray(inputs.token_fields["attention_mask"], bool)[..., None]
    first = trainer.initial_state()

    def with_pixels(pixels):
        return dataclasses.replace(inputs, conditioning={**inputs.conditioning, "pixel_values": pixels})

    batch = {"text": with_pixels(inputs.conditioning["pixel_values"]).take_rows(jnp.arange(rows) % 2)}
    step = trainer.compile(first, batch)
    stepped, *_ = step(jax.tree.map(jnp.copy, first), batch)
    for actual, wanted in zip(jax.tree.leaves(fitted.variables), jax.tree.leaves(stepped.variables),
                              strict=True):
        np.testing.assert_array_equal(actual, wanted)

    @as_given
    def trained(pixels):
        # A fresh copy of the first state a draw: a step takes its state's buffers.
        given = with_pixels(jnp.asarray(pixels))
        state, *_ = step(jax.tree.map(jnp.copy, first), {"text": given.take_rows(jnp.arange(rows) % 2)})
        return jnp.where(valid, logits(state.variables, given), 0)

    def plain(model, variables):
        @jax.jit
        def run(pixels):
            given = with_pixels(pixels.astype(model.dtype))
            _, gradient, _ = _stepped(model, variables, given)
            return jnp.where(valid, model.apply(_trained(variables, gradient), given.tokens,
                                                **given.kwargs()), 0)
        return run

    exact = ModelConfig.from_model(loaded.model).with_dtype("float64").build()
    pixels = np.asarray(inputs.conditioning["pixel_values"])

    def draw(seed):
        rng = np.random.default_rng([1305, seed])
        return (pixels + rng.standard_normal(pixels.shape).astype(np.float32) * 0.01,)

    assert_as_exact(trained, dew_path(plain(loaded.model, loaded.variables)), draw, "gemma3 trainer step",
                    seeds=TRAINER_STEP_SEEDS, truth_fn=plain(exact, widened(loaded.variables)))


@pytest.fixture(scope='module')
@attending("reference")
def gemma4_video_batch():
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata

    loaded = Pretrained.load(
        FIXTURE.parent / "gemma4-native-tiny", dtype="float32"
    )
    native = loaded.processor
    if native is None:
        raise ValueError('the Gemma4 fixture requires its saved Processor')
    processor = AutoProcessor.from_pretrained(
        str(FIXTURE.parent / "gemma4-native-tiny"), local_files_only=True)
    vision = native.config.get('vision_config')
    if not isinstance(vision, dict):
        raise ValueError('the Gemma4 fixture requires its vision configuration')
    patch, pool = vision['patch_size'], vision['pooling_kernel_size']
    side = patch * pool
    frame = (np.arange(side * side * 3).reshape(side, side, 3) % 256).astype(np.uint8)
    videos = [np.stack([frame, np.roll(frame, 3, axis=1)]),
              np.stack([np.flip(frame, axis=0), np.roll(frame, 5, axis=0)])]
    # Nine image tokens exceed the tiny sliding window of four, exercising
    # window AND (causal OR vision-group), not an unbounded group override.
    image = np.tile(frame, (3, 3, 1))
    images = [[image], [np.roll(image, 3, axis=0)]]
    video_token, image_token = processor.video_token, processor.image_token
    text = [f'{video_token} {image_token} token4',
            f'{image_token} {video_token} token5']
    metadata = [VideoMetadata(total_num_frames=2, fps=2.0, width=side, height=side,
                              frames_indices=[0, 1]) for _ in videos]
    # Documented per-call options match the tiny tower; serialized video
    # defaults describe the released patch16/pool3 geometry.
    values = dict(processor(
        text=text, images=images, videos=videos, padding=True, return_tensors='np',
        images_kwargs={'do_resize': False, 'max_soft_tokens': 70},
        videos_kwargs={'patch_size': patch, 'pooling_kernel_size': pool,
                       'do_resize': False, 'do_sample_frames': False,
                       'max_soft_tokens': 70, 'input_data_format': 'channels_last',
                       'video_metadata': metadata}))
    return loaded, values


@attending("reference")
@pytest.mark.parametrize('grouped', [False, True], ids=['causal_without_mmtypes', 'vision_groups'])
def test_gemma4_mixed_video_forward_matches_unmodified_reference(gemma4_video_batch, grouped):
    import torch
    from transformers import Gemma4ForConditionalGeneration

    loaded, original = gemma4_video_batch
    values = dict(original)
    if not grouped:
        del values['mm_token_type_ids']
    inputs = loaded.processor.from_hf(values)
    if not grouped:
        assert 'image_groups' not in inputs.token_fields
    reference = Gemma4ForConditionalGeneration.from_pretrained(
        FIXTURE.parent / 'gemma4-native-tiny', dtype=torch.float32).eval()
    reference.set_attn_implementation('eager')
    with torch.no_grad():
        expected = reference(**{name: torch.from_numpy(value) for name, value in values.items()},
                             use_cache=False).logits.numpy()
    actual = jax.jit(lambda variables: loaded.model.apply(
        variables, inputs.tokens, **inputs.kwargs()))(loaded.variables)
    valid = np.asarray(values['attention_mask'], dtype=bool)
    np.testing.assert_allclose(np.asarray(actual)[valid], expected[valid], atol=1e-4, rtol=0)


@attending("reference")
def test_gemma4_standardization_buffers_are_frozen_by_real_adamw_training(tmp_path):
    """The exported HF buffers stay bitwise unchanged while AdamW updates weights."""
    directory = FIXTURE.parent / "gemma4-tiny-mm"
    loaded = Pretrained.load(directory, dtype="float32")
    patches = np.load(directory / "pixels.npy")
    batch, count, _ = patches.shape
    side = int(count ** 0.5)
    patch = loaded.model.vision.patch_size
    images = patches.reshape(batch, side, side, patch, patch, 3).transpose(
        0, 5, 1, 3, 2, 4).reshape(batch, 1, 3, side * patch, side * patch)
    tokens = jnp.asarray(np.load(directory / "input_ids.npy"))
    marks = tokens == loaded.model.image_token_id
    inputs = ModelInputs(tokens, {"image_indices": jnp.where(marks, jnp.cumsum(marks, axis=1) - 1, -1)},
                         {"pixel_values": jnp.asarray(images)})
    rows = 2 * jax.device_count()
    repeated = inputs.take_rows(jnp.arange(rows) % 2)
    objective = LMObjective(loaded, tokens.shape[1] - 1,
                            ema_decay=None, pad_id=0)
    data = Loader(train=lambda partition: iter([{"text": repeated}]), val=None, records=rows, batch=rows)
    trainer = Trainer(objective, optax.adamw(1e-3, weight_decay=0.1), key=jax.random.key(12),
                      mesh=MeshSpec(), advanced=TrainerAdvanced(layout=Layout(min_shard=2**30)))
    state = trainer.fit(data, steps=1, log_every=1)
    loaded.save(tmp_path, variables=state.variables)
    before = load_file(str(directory / "model.safetensors"))
    after = load_file(str(tmp_path / "model.safetensors"))
    for name in ("std_bias", "std_scale"):
        key = "model.vision_tower." + name
        np.testing.assert_array_equal(after[key], before[key])
    for name in before:
        if name.endswith("layer_scalar"):
            np.testing.assert_array_equal(after[name], before[name])
    trained = "model.vision_tower.patch_embedder.input_proj.weight"
    # AdamW moved the trained weight: an update is a structural change, exact inequality says enough.
    assert not np.array_equal(after[trained], before[trained])


def _one_layer_negated(gradient):
    """The gradient with the first decoder layer's subtree negated: a sign
    slip in one layer's backward that leaves every shape alone."""
    def walk(node):
        if not isinstance(node, dict):
            return node, False
        if "layers_0" in node:
            return {**node, "layers_0": jax.tree.map(jnp.negative, node["layers_0"])}, True
        out, found = {}, False
        for key, value in node.items():
            out[key], hit = walk(value) if not found else (value, False)
            found = found or hit
        return out, found

    negated, found = walk(gradient)
    assert found, "no layers_0 subtree in the gradient"
    return negated


def _wrong_inputs(family: str, inputs: ModelInputs, text: bool = False) -> ModelInputs:
    """One plausible integration bug per family that the parity assertion must catch; over token rows alone
    (`text`), whose fields no family's media slip reads, the rows' validity read inverted, which moves
    every valid token's keys and positions."""
    if text:
        validity = inputs.token_fields[VALIDITY_FIELD]
        inverted = (1 - validity).astype(validity.dtype)
        return dataclasses.replace(inputs, token_fields={**inputs.token_fields, VALIDITY_FIELD: inverted})
    if family == "gemma4":
        # The 2D position tables read (x, y); swapping them is the natural slip.
        positions = inputs.conditioning["image_position_ids"]
        return dataclasses.replace(
            inputs, conditioning={**inputs.conditioning, "image_position_ids": positions[..., ::-1]}
        )
    if family == "qwen35":
        # Text-only rotary coordinates instead of the interleaved spatial ones.
        return dataclasses.replace(inputs, token_fields={
            name: value for name, value in inputs.token_fields.items() if name != "rotary_positions"})
    if family == "gemma3":
        # Image tokens attend each other both ways; reading them causally keeps every shape.
        return dataclasses.replace(inputs, token_fields={
            name: value for name, value in inputs.token_fields.items() if name != "image_groups"})
    if family == "gemma3n":
        # The reference hands its audio encoder the inverted mask; getting
        # the polarity wrong keeps every shape.
        mask = inputs.conditioning["input_features_mask"]
        return dataclasses.replace(inputs, conditioning={**inputs.conditioning, "input_features_mask": ~mask})
    # Llama 4 orders local tiles before the global tile; reversing them keeps
    # every shape and count.
    pixels = inputs.conditioning["pixel_values"]
    return dataclasses.replace(inputs, conditioning={**inputs.conditioning, "pixel_values": pixels[:, ::-1]})


def _real_pixels(inputs: ModelInputs, gradient: jax.Array) -> jax.Array:
    """The per-image gradient in the reference's flat image order, without padding."""
    lengths = np.asarray(inputs.conditioning["image_lengths"])
    grid = inputs.conditioning.get("image_grid_thw")
    if grid is None:
        return jnp.concatenate([gradient[row, :int(count)] for row, count in enumerate(lengths)])
    # The image sizes read on the host: a concrete grid indexed as an array inside a jit is traced, which
    # left Qwen 3.5's drawn arm untraceable (rows 4748, 5236).
    grid = np.asarray(grid)
    return jnp.concatenate([gradient[row, image, :int(np.prod(grid[row, image]))]
                            for row, count in enumerate(lengths) for image in range(int(count))])


def _family(family: str):
    """A family's loaded checkpoint, its actual processor's inputs and its
    references' directory."""
    pytest.importorskip("torchvision", reason="the vision extra supplies the actual processors")
    references, checkpoint = FAMILIES[family]
    directory = FIXTURE.parent / references
    source = FIXTURE.parent / checkpoint
    loaded = Pretrained.load(source, dtype="float32")
    images = np.load(directory / "raw_images.npy")
    waveforms = sorted(source.glob("waveform_*.npy"))
    assert loaded.processor is not None
    inputs = loaded.processor(json.loads((directory / "prompts.json").read_text()),
                              images=[[images[0]], [images[1], images[2]]],
                              audio=[np.load(path) for path in waveforms] if waveforms else None)
    return loaded, inputs, directory


@pytest.fixture(scope="module", params=sorted(FAMILIES))
@attending("reference")
def family_source(request):
    return request.param, *_family(request.param)


@pytest.fixture(scope="module", params=sorted(set(FAMILIES) - DRAWN))
@attending("reference")
def source_draw(request):
    """A family whose numerics are held on its source draw (multimodal_families.DRAWN's others)."""
    return request.param, *_family(request.param)


@attending("reference")
def test_training_reaches_the_gemma3n_vision_drop_path():
    """`train` reaches Gemma 3n's MobileNet through the wrapper: with a
    drop-path rate the training forward depends on the dropout key, without
    one nothing else in the model draws, and evaluation is the model without
    the rate, bit for bit."""
    loaded, inputs, _ = _family("gemma3n")
    dropping = loaded.model.clone(vision=dataclasses.replace(loaded.model.vision, drop_path_rate=0.4))

    def forwards(model, *seeds, train):
        """`model`'s logits under each seed's dropout key, one program for them all."""
        run = jax.jit(lambda variables, key: model.apply(
            variables, inputs.tokens, **inputs.kwargs(), train=train, rngs={"dropout": key}))
        return [np.asarray(run(loaded.variables, jax.random.key(seed))) for seed in seeds]

    valid = np.asarray(inputs.token_fields["attention_mask"])
    np.testing.assert_array_equal(*forwards(loaded.model, 1, 2, train=True))
    one, other = forwards(dropping, 1, 2, train=True)
    # Another seed is a structural change: exact inequality says enough.
    assert not np.array_equal(one[valid], other[valid])
    np.testing.assert_array_equal(*forwards(dropping, 1, train=False),
                                  *forwards(loaded.model, 1, train=False))


@functools.cache
def _audio(name: str):
    """The Gemma audio fixture `name`, loaded once a process: the model, its processor's inputs over the
    fixture's prompts and waveforms, and its reference."""
    pytest.importorskip("torchvision", reason="the vision extra supplies the actual Gemma processors")
    directory = FIXTURE.parent / name
    loaded = Pretrained.load(directory, dtype="float32")
    meta = json.loads((directory / "meta.json").read_text())
    assert loaded.processor is not None
    inputs = loaded.processor(
        meta["prompts"], audio=[np.load(directory / f"waveform_{index}.npy") for index in range(2)]
    )
    return loaded, inputs, np.load(directory / "reference.npz")


@pytest.fixture(scope="module", params=["gemma-3n-audio-tiny", "gemma-4-audio-tiny"])
@attending("reference")
def audio_source(request):
    return _audio(request.param)


@attending("reference")
def test_audio_only_processor_forward_and_greedy_continuation_match_reference(audio_source):
    """Waveforms through the actual Gemma processors and native audio towers.

    Valid-logit errors 3.2e-7 (Gemma 3n, fixed slots and padding embeddings)
    and 2.3e-7 (Gemma 4, one slot per encoded frame) at tolerance 1e-4;
    greedy continuation matches, including Gemma 3n's hard-range samples.
    """
    loaded, inputs, reference = audio_source
    np.testing.assert_array_equal(inputs.tokens, reference["input_ids"])
    valid = np.asarray(inputs.token_fields["attention_mask"])
    logits = jax.jit(lambda variables: loaded.model.apply(variables, inputs.tokens, **inputs.kwargs()))(
        loaded.variables
    )
    np.testing.assert_allclose(np.asarray(logits)[valid], reference["logits"][valid], atol=1e-4, rtol=0)
    generated = loaded.text_generation()(inputs, 3, key=jax.random.key(1), sampling=Sampling(temperature=0))
    np.testing.assert_array_equal(generated.tokens[:, -3:], reference["generated"][:, -3:])


@attending("reference")
def test_a_gemma4_audio_models_prediction_depths_read_its_audio_frames():
    """A Gemma 4 audio model with a prediction depth initializes and trains with its audio, and the
    depth reads the embeddings the main forward read, its audio frames in place: its states are
    the language model's depth over the main forward's own prepared embeddings, bitwise."""
    loaded, inputs, _ = _audio("gemma-4-audio-tiny")
    model = loaded.model.clone(language_model=loaded.model.language_model.clone(num_nextn_predict_layers=1))
    objective = LMObjective(model, inputs.tokens.shape[1] - 1, ema_decay=None, pad_id=0, mtp_weight=1.0)
    fields = {name: value for name, value in inputs.kwargs().items()
              if name not in ("conditioning", "image_indices", "audio_indices")}

    @jax.jit
    def read(key):
        """The depth's states, the language model's own over the prepared embeddings, and a step's loss."""
        variables = model.init(key, inputs.tokens, **inputs.kwargs())
        hidden, sown = model.apply(variables, inputs.tokens, **inputs.kwargs(), method="hidden_states",
                                   mutable=["embeddings"])
        depths = model.apply(variables, hidden, inputs.tokens, **inputs.kwargs(), method="mtp_hidden_states")
        language = {collection: tree["language_model"] for collection, tree in variables.items()
                    if "language_model" in tree}
        over_prepared = model.language_model.apply(
            language, hidden, inputs.tokens, method="mtp_hidden_states",
            input_embeddings=sown["embeddings"]["language_model"]["prepared"], **fields)
        statistics, _ = objective.loss(variables, {"text": inputs},
                                       Step(step=jnp.int32(0), key=jax.random.key(1), ema=None))
        return depths, over_prepared, objective.reduce_loss(statistics)[0]

    depths, over_prepared, loss = read(jax.random.key(0))
    assert len(depths) == 1 and np.isfinite(float(loss))
    for mine, theirs in zip(depths, over_prepared, strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


@attending("reference")
def test_source_processor_and_cached_generation_match_reference(family_source):
    """Actual processors to native models: Gemma4's padded patches with active
    clipping and its video placeholder decode rule, Qwen3.5's packed
    channel-time patches with spatial M-RoPE, Llama4's local and global tiles,
    Gemma3n's MobileNet features, hard vocabulary ranges, fixed audio slots
    and per-layer input masking beside its conformer audio: each family's processor encodes the
    reference's ids, and its cached greedy continuation is the reference's."""
    _, loaded, inputs, directory = family_source
    np.testing.assert_array_equal(inputs.tokens, np.load(directory / "input_ids.npy"))
    generated = loaded.text_generation()(inputs, 3, key=jax.random.key(1), sampling=Sampling(temperature=0))
    np.testing.assert_array_equal(generated.tokens[:, -3:], np.load(directory / "continuation.npy"))


def _stepped(model, variables, inputs):
    """`model`'s summed next-token loss over `inputs` from `variables`, and its gradient in every parameter
    and in the pixels (an empty one for text alone, which reads none)."""
    objective = LMObjective(model, inputs.tokens.shape[1] - 1, ema_decay=None, pad_id=0)
    step = Step(step=jnp.int32(0), key=jax.random.key(4), ema=None)
    seeing = "pixel_values" in inputs.conditioning

    def loss(params, pixels):
        data = (dataclasses.replace(inputs, conditioning={**inputs.conditioning, "pixel_values": pixels})
                if seeing else inputs)
        statistics, _ = objective.loss({**variables, "params": params}, {"text": data}, step)
        return objective.reduce_loss(statistics)[0]

    value, (gradient, pixels) = jax.value_and_grad(loss, argnums=(0, 1))(
        variables["params"], inputs.conditioning["pixel_values"] if seeing else jnp.zeros(0))
    return value, gradient, pixels


def _trained(variables, gradient):
    """`variables` after one SGD step of LEARNING_RATE along `gradient` (tools/multimodal_reference.py's
    step)."""
    optimizer = optax.sgd(LEARNING_RATE)
    params = variables["params"]
    updates, _ = optimizer.update(gradient, optimizer.init(params), params)
    return {**variables, "params": optax.apply_updates(params, updates)}


@attending("reference")
def test_source_steps_match_reference(source_draw):
    """Logits, loss, pixel gradient and all-parameter SGD against the reference's forward and backward.

    The valid logits, the loss, the pixel gradient and the post-SGD logits are each as exact as the
    reference's (`assert_as_exact_as_the_reference`), the truth the reference's float64 twin taking
    the same step, and the rule still fails the family's characteristic slip in its inputs and one
    layer's gradient with its sign flipped. Whatever order a backend sums Gemma 3n's layer-scale
    gradients in moves Dew's error and the reference's alike, so no margin for it is chosen.
    """
    family, loaded, inputs, directory = source_draw
    valid = np.asarray(inputs.token_fields["attention_mask"])

    def forward_over(given):
        # Compiled, where op by op the forwards took a third of the test (ledger 3894).
        run = jax.jit(lambda variables: loaded.model.apply(variables, given.tokens, **given.kwargs()))
        return lambda variables: np.asarray(run(variables))[valid]

    forward = forward_over(inputs)
    expected, truth = (np.load(directory / name)[valid] for name in ("logits.npy", "logits_f64.npy"))
    assert_as_exact_as_the_reference(forward(loaded.variables), expected, truth, f"{family} logits")
    with pytest.raises(GateFailure):
        assert_as_exact_as_the_reference(forward_over(_wrong_inputs(family, inputs))(loaded.variables),
                                         expected, truth, f"{family} logits of a slip")
    value, gradient, pixels = jax.jit(lambda variables: _stepped(loaded.model, variables, inputs))(
        loaded.variables)
    expected = json.loads((directory / "training.json").read_text())
    truth = json.loads((directory / "training_f64.json").read_text())
    assert_as_exact_as_the_reference(np.asarray(value), np.asarray(expected["loss"]),
                                     np.asarray(truth["loss"]), f"{family} loss")
    assert_as_exact_as_the_reference(_real_pixels(inputs, pixels),
                                     np.load(directory / "pixel_gradient.npy"),
                                     np.load(directory / "pixel_gradient_f64.npy"),
                                     f"{family} pixel gradient")
    reference = np.load(directory / "updated_logits.npy")[valid]
    updated = np.load(directory / "updated_logits_f64.npy")[valid]

    wide = ModelConfig.from_model(loaded.model).with_dtype("float64").build()

    def exact(variables):
        return wide.apply(variables, inputs.tokens, **inputs.kwargs())

    def terms(variables):
        """Each valid logit's float64 terms over the step, which size its row's rounding: the whole
        model widened, its language model and towers with the wrapper, one trace of it for both calls."""
        with jax.enable_x64(new_val=True):
            return np.asarray(float64_terms(exact, widened(variables))[1])[valid]

    stepped = _trained(loaded.variables, gradient)
    assert_as_exact_as_the_reference(forward(stepped), reference, updated,
                                     f"{family} post-SGD logits", terms=terms(stepped))
    # The rule still catches one layer's gradient with its sign flipped.
    slip = _trained(loaded.variables, _one_layer_negated(gradient))
    with pytest.raises(GateFailure):
        assert_as_exact_as_the_reference(forward(slip), reference, updated,
                                         f"{family} post-SGD logits of a slip", terms=terms(slip))


@attending("reference")
def test_source_trained_export_and_frozen_buffers_match_reference(family_source, tmp_path):
    """The model with every parameter moved, each leaf by a draw of its own as a step of training moves it,
    exports under the source's tensor names and reloads to the moved model, every leaf of it, its
    non-parameter collections (Gemma4's standardization and clipping buffers) as loaded. Qwen3.5's root
    tie_word_embeddings=False overrides its nested text flag: tying the head misses this move. The gradient a
    step takes is test_source_steps_match_reference's; moved by one here, Gemma 3n's took 129 s (row
    14080)."""
    _, loaded, _, _ = family_source
    stepped = {**loaded.variables, "params": moved_apart(loaded.variables["params"], jax.random.key(7), 1e-2)}
    loaded.save(tmp_path / "trained", variables=stepped)
    assert_restores(loaded.model, stepped, Pretrained.load(tmp_path / "trained", dtype="float32"))


SEEDS = {"gemma3": 256, "llama4": 512}
"""Each drawn site's declared seeds (multimodal_families.DRAWN), sized by `seeds_for` paired as its recording
confirmed them."""
SLIP_SEEDS = {"gemma3": 256, "llama4": 64}
"""The seeds a site's slip draws (`test_a_drawn_sites_slip_fails_its_check`): a slip needs only the seeds
that decide it, and fewer than that raise Inconclusive, which the test refuses; llama4's two slips are
decided at 32 on armada (row 6960), 64 holding them with room."""


def drawing(family: str):
    """`draw(seed)` of `family`: three images of its source draw's shape, under its prompts one in the first
    row and two in the second, and for a family that hears, waveforms of its clips' lengths, which the
    reference's processor reads; and their encoding by the family's own processor, each leaf `dew.<index>`
    in its tree's order, which Dew reads."""
    loaded, _, directory = _family(family)
    shape = np.load(directory / "raw_images.npy").shape
    waveforms = sorted((FIXTURE.parent / FAMILIES[family][1]).glob("waveform_*.npy"))
    clips = [np.load(path).shape for path in waveforms]
    prompts = json.loads((directory / "prompts.json").read_text())

    def draw(seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng([493, seed])
        raw = {"images": rng.integers(0, 256, shape, dtype=np.uint8),
               **{f"audio_{clip}": (rng.standard_normal(length) * 0.1).astype(np.float32)
                  for clip, length in enumerate(clips)}}
        images = raw["images"]
        encoded = loaded.processor(prompts, images=[[images[0]], [images[1], images[2]]],
                                   audio=[raw[f"audio_{clip}"] for clip in range(len(clips))] or None)
        leaves = jax.tree.leaves(encoded)
        return {**raw, **{f"dew.{index}": np.asarray(leaf) for index, leaf in enumerate(leaves)}}
    return draw


def drawing_text(family: str):
    """`draw(seed)` of `family`'s text site: four rows of drawn token ids alone, `ids`, laid as
    `multimodal_families.text_rows` lays them for both models; and Dew's inputs of them, each leaf
    `dew.<index>` in its tree's order."""
    loaded, _, _ = _family(family)

    def draw(seed: int) -> dict[str, np.ndarray]:
        shape = (len(TEXT_LENGTHS), max(TEXT_LENGTHS))
        ids = np.random.default_rng([495, seed]).integers(*TEXT_IDS, shape)
        leaves = jax.tree.leaves(loaded.processor.from_hf(text_rows(ids)))
        return {"ids": ids, **{f"dew.{index}": np.asarray(leaf) for index, leaf in enumerate(leaves)}}
    return draw


def computing(family: str, *, slipped: str | None = None, text: bool = False):
    """`dew(dtype, inputs)` of `family` over a draw's encoding (`drawing`), at `dtype` (the model rebuilt in
    float64 for a float64 run, `ModelConfig.with_dtype`): its logits at every valid position, the summed
    next-token loss, its pixel gradient in the reference's image order (`_real_pixels`, over the encoding's
    image counts, which every draw shares) and the logits after one SGD step on every parameter
    (multimodal_families.OUTPUTS), or over a `text` draw's token rows alone (`drawing_text`) all but the
    pixel gradient (TEXT_OUTPUTS). A run `slipped` "inputs" takes the family's characteristic slip
    (`_wrong_inputs`) into its logits and loss, one `slipped` "gradient" one layer's gradient with its sign
    flipped (`_one_layer_negated`) into its step."""
    loaded, sample, _ = _family(family)
    if text:
        # Every text draw lays its rows alike (`text_rows`): any ids give the tree.
        laid = np.full((len(TEXT_LENGTHS), max(TEXT_LENGTHS)), TEXT_IDS[0])
        sample = loaded.processor.from_hf(text_rows(laid))
    tree = jax.tree.structure(sample)

    def dew(dtype, inputs) -> dict:
        encoded = jax.tree.unflatten(tree, [inputs[f"dew.{index}"] for index in range(tree.num_leaves)])
        model = (loaded.model if dtype == jnp.float32
                 else ModelConfig.from_model(loaded.model).with_dtype("float64").build())
        encoded, variables = jax.tree.map(
            lambda leaf: jnp.asarray(leaf, dtype) if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating)
            else leaf, (encoded, loaded.variables))
        valid = jnp.asarray(encoded.token_fields["attention_mask"], bool)[..., None]

        def forward(variables, given):
            return model.apply(variables, given.tokens, **given.kwargs())

        given = _wrong_inputs(family, encoded, text) if slipped == "inputs" else encoded
        value, gradient, pixels = _stepped(model, variables, given)
        trained = _trained(variables, _one_layer_negated(gradient) if slipped == "gradient" else gradient)
        found = {"logits": jnp.where(valid, forward(variables, given), 0), "loss": value,
                 "updated_logits": jnp.where(valid, forward(trained, encoded), 0)}
        return found if text else {**found, "pixel_gradient": _real_pixels(sample, pixels)}
    return dew


def pipeline_arms(arms: str):
    """tools/venv_reference.py's `multimodal-<family>` site (`arms` its family) or `multimodal-<family>-text`
    site (`<family>/text`, its float64 truths alone: `TEXT_TRUTHS`): its recording, draw, Dew run and
    leaves."""
    family, _, kind = arms.partition("/")
    if kind == "text":
        return text_recording(family), drawing_text(family), computing(family, text=True), TEXT_OUTPUTS
    return FIXTURE.parent / FAMILIES[family][0] / "recording.npz", drawing(family), computing(family), OUTPUTS


def text_recording(family: str) -> Path:
    """`family`'s text site's recording: its float64 truths alone (`TEXT_TRUTHS`)."""
    return FIXTURE.parent / FAMILIES[family][0] / "recording-text.npz"


@attending("reference")
@pytest.mark.parametrize("family", sorted(DRAWN))
def test_a_drawn_site_is_on_par_with_its_reference(family):
    """A drawn site's leaves, on par with the reference's (check 1), the truth the reference's float64 twin
    taking the same step: a family's valid logits, its summed next-token loss, its pixel gradient and its
    logits after one SGD step of every parameter over drawn images and audio."""
    assert_arms_as_recorded(pipeline_arms(family), f"multimodal-{family}", SEEDS[family], family)


@attending("reference")
@pytest.mark.parametrize("slipped", ["inputs", "gradient"])
@pytest.mark.parametrize("family", sorted(DRAWN))
def test_a_drawn_sites_slip_fails_its_check(family, slipped):
    """`test_a_drawn_site_is_on_par_with_its_reference`'s site with its characteristic slip, or one layer's
    gradient with its sign flipped, in its narrow arm alone fails the same check, decided: a slip the
    site leaves undecided (`Inconclusive`, a `GateFailure` too) is no slip caught. A test of its own, as
    each is a check-1 run of the site's whole draws."""
    recording, draw, dew, leaves = pipeline_arms(family)
    slip = computing(family, slipped=slipped)
    with pytest.raises(GateFailure) as failed:
        # The slip is the narrow arm's alone: the truth stays the recorded one's (`dew`'s float64 run).
        assert_arms_as_recorded(
            (recording, draw, lambda dtype, inputs: (dew if dtype == jnp.float64 else slip)(dtype, inputs),
             leaves), f"multimodal-{family}", SLIP_SEEDS[family], f"{family} slipped {slipped}")
    assert not isinstance(failed.value, Inconclusive)


def _float32_values_in_float64(loaded, inputs) -> int:
    """The float32 values the gradient of `loaded`'s summed logits over `inputs` makes, the model built in
    float64 (`ModelConfig.with_dtype`, its towers too) over its variables and inputs widened."""
    with jax.enable_x64(new_val=True):
        wide = ModelConfig.from_model(loaded.model).with_dtype("float64").build()
        variables, data = widened((loaded.variables, inputs))

        def summed(params):
            return jnp.sum(wide.apply({**variables, "params": params}, data.tokens, **data.kwargs()))

        return float32_values(jax.make_jaxpr(jax.grad(summed))(variables["params"]).jaxpr)


@attending("reference")
def test_a_float64_gemma4_audio_tower_computes_in_float64_throughout():
    """Gemma 4's audio tower built in float64 attends, forward and backward, with no float32 value: its
    projections and relative positions, float32 in a narrower model, read `at_least_fp32` (ledger 3332)."""
    loaded, inputs, _ = _audio("gemma-4-audio-tiny")
    assert _float32_values_in_float64(loaded, inputs) == 0


