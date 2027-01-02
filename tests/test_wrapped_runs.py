"""A run whose model computes inside wrappers (a bound LoRA, a run's quantized
training, a checkpoint's input quantization) records them in the order they
were applied (`ModelConfig.wrappers`), and its public loader rebuilds the same
model: the same wrappers, in the same order, computing what the run computed."""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from affine_run import Replaying
from model_support import attending

import dew
from dew.config import TrainerConfig
from dew.config.lm import LMRunConfig
from dew.data.dataset import Loader
from dew.interop import Pretrained
from dew.lora import AdapterRecord, LoRA
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.quantization import QUANTIZATION, InputQuantization, Quantization
from dew.registry import ModelConfig
from dew.training import Checkpoints

pytestmark = pytest.mark.mesh

FIXTURES = Path(__file__).parent / "fixtures"
BATCH, SEQ = 8, 8
IDS = jnp.asarray([[3, 4, 5, 6, 7, 8, 9, 10]], jnp.int32)


def stream(vocab: int) -> Replaying:
    """The same batch of token windows each step, below `vocab`."""
    windows = np.random.RandomState(0).randint(1, vocab, (BATCH, SEQ + 1)).astype(np.int32)
    return Replaying(lambda position: {"text": windows})


def trained_run(directory, objective, vocab, quantization=None):
    """Train `objective` one step as a run under `directory` and load the run back as `dew.pipeline` does."""
    config = LMRunConfig(trainer=TrainerConfig(checkpoint_dir=str(directory), steps=1,
                                               eval_every=None, checkpoint_every=1,
                                               compilation_cache_dir=None, quantization=quantization))
    state = config.train(objective, Loader(lambda partition: stream(vocab), None, None, BATCH), name="run")
    Checkpoints(str(directory / "run")).wait()
    return state, dew.pipeline(str(directory / "run"))


def wrappers(model) -> tuple[type, ...]:
    return tuple(type(wrapper) for wrapper in ModelConfig.from_model(model).wrappers)


def rebuilt_with(model, *kept: type):
    """`model` rebuilt from its record with only the wrappers of the `kept` types."""
    config = ModelConfig.from_model(model)
    return dataclasses.replace(
        config, wrappers=tuple(wrapper for wrapper in config.wrappers if isinstance(wrapper, kept))).build()


def logits(model, variables):
    return np.asarray(jax.jit(model.apply)(variables, IDS))


def decoder() -> CausalTransformer:
    return CausalTransformer(vocab_size=64, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                             mlp_features=32, max_seq_len=16)


@attending("reference")
@pytest.mark.parametrize("order", ["lora, then the trainer's quantization", "quantization, then lora"])
def test_a_run_reloads_its_lora_and_quantization_in_the_order_it_trained_them(tmp_path, order):
    """A LoRA run the trainer quantizes holds the adapter inside the
    quantization; a quantized model adapted afterwards holds them the other way
    round. Each reloads with its own order, computing the run's logits bit for
    bit, and the quantization is live: without it the same weights compute
    other logits."""
    pytest.importorskip("qwix")
    base = decoder()
    variables = base.init(jax.random.key(0), IDS)
    lora = LoRA(rank=2, modules=("q_proj",))
    if order.startswith("lora"):
        adapter = lora.apply(base, variables, key=jax.random.key(1))
        objective = LMObjective(adapter.model, SEQ, variables=adapter.variables)
        state, task = trained_run(tmp_path, objective, 64, quantization=Quantization())
        expected = (AdapterRecord, Quantization)
    else:
        adapter = lora.apply(Quantization().apply(base), variables, key=jax.random.key(1))
        objective = LMObjective(adapter.model, SEQ, variables=adapter.variables)
        state, task = trained_run(tmp_path, objective, 64)
        expected = (Quantization, AdapterRecord)

    assert wrappers(objective.model) == wrappers(task.model) == expected
    np.testing.assert_array_equal(logits(task.model, task.variables),
                                  logits(objective.model, state.variables))
    unquantized = rebuilt_with(task.model, AdapterRecord)
    assert float(np.max(np.abs(logits(unquantized, task.variables) - logits(task.model, task.variables)))) > 0


@attending("reference")
@pytest.mark.parametrize("fixture", ["modelopt/mixed", "modelopt/tiny", "nvfp4_qdq/e4m3"],
                         ids=["modelopt fp8 and nvfp4", "modelopt nvfp4", "compressed-tensors nvfp4"])
def test_a_run_of_an_input_quantized_checkpoint_reloads_with_its_input_quantization(tmp_path, fixture):
    """A ModelOpt or compressed-tensors FP8 or NVFP4 checkpoint computes with
    its input quantization (`InputQuantization`); a run of it records the
    scheme, keeps the per-Linear scales in its variables (`QUANTIZATION`) and
    reloads computing the run's logits bit for bit, which the same weights
    without the scheme do not."""
    pytest.importorskip("qwix")
    source = Pretrained.load(FIXTURES / "codecs" / fixture, dtype="float32")
    objective = LMObjective(source.model, SEQ, variables=source.variables)
    state, task = trained_run(tmp_path, objective, 90)

    recorded = ModelConfig.from_model(task.model).wrappers
    assert recorded == ModelConfig.from_model(source.model).wrappers
    assert len(recorded) == 1 and isinstance(recorded[0], InputQuantization)
    assert jax.tree.leaves(task.variables[QUANTIZATION])
    np.testing.assert_array_equal(logits(task.model, task.variables), logits(source.model, state.variables))
    plain = rebuilt_with(task.model)
    assert float(np.max(np.abs(logits(plain, task.variables) - logits(task.model, task.variables)))) > 0


@attending("reference")
def test_an_input_quantized_run_resumes_from_its_record_where_two_steps_would_end(tmp_path):
    """A run of an input-quantized checkpoint resumed from its own record
    rebuilds the model with no source at hand: its `init` declares the scales
    the record names (`InputQuantization.sites`), which the checkpoint then
    restores, so one step and a resumed second end where two uninterrupted
    steps end, scales and weights bit for bit."""
    from dew.config import RunConfig

    source = Pretrained.load(FIXTURES / "codecs" / "nvfp4_qdq" / "e4m3", dtype="float32")

    def run(directory, steps, record=None):
        config = record or LMRunConfig(model=ModelConfig.from_model(source.model),
                                       trainer=TrainerConfig(checkpoint_dir=str(directory),
                                                                                                         steps=steps,
                                                                                                         eval_every=None,
                                                                                                         checkpoint_every=1,
                                                                                                         compilation_cache_dir=None))
        objective = (LMObjective(record.model.build(), SEQ) if record
                     else LMObjective(source.model, SEQ, variables=source.variables))
        state = config.train(objective, Loader(lambda partition: stream(96), None, None, BATCH), name="run")
        Checkpoints(str(directory / "run")).wait()
        return state

    whole = run(tmp_path / "whole", 2)
    run(tmp_path / "stopped", 1)
    record = RunConfig.load(str(tmp_path / "stopped" / "run"))
    assert isinstance(record, LMRunConfig) and isinstance(record.model.wrappers[0], InputQuantization)
    resumed = run(tmp_path / "stopped", 2, dataclasses.replace(
        record, trainer=dataclasses.replace(record.trainer, steps=2)))
    assert int(resumed.step) == int(whole.step) == 2
    assert jax.tree.leaves(resumed.variables[QUANTIZATION])
    for before, after in zip(jax.tree.leaves(whole.variables), jax.tree.leaves(resumed.variables),
                             strict=True):
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
