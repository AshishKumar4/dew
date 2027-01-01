"""recipes/lm/train.py: what it refuses, and a run over real token files."""

import dataclasses
import functools
import json
import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending
from token_support import write_token_corpus

from dew import registry
from dew.config import ObjectiveConfig, TrainerConfig
from dew.config.lm import LMRunConfig
from dew.data import Loading, presets
from dew.data.dataset import Loader
from dew.data.sources.tokens import TokenFiles
from dew.objectives.lm.objective import LMObjective

pytestmark = pytest.mark.mesh

REPO_ROOT = Path(__file__).resolve().parents[1]
SEQ = 32


# The committed byte-level BPE a run can train with offline.
def write_token_files(root, train_tokens, val_tokens, tokenizer="byte", eos_id=None):
    rng = np.random.RandomState(0)
    splits = []
    for count in (train_tokens, val_tokens):
        tokens = rng.randint(1, 250, count).astype(np.uint8)
        if eos_id is not None:
            tokens[::7] = eos_id
        splits.append(tokens)
    return write_token_corpus(root, *splits, tokenizer=tokenizer, eos_id=eos_id)


def tiny(default: LMRunConfig, model: str = "{}", objective: str | None = None,
         objective_fields: Mapping[str, object] = MappingProxyType({})) -> LMRunConfig:
    """`default` with its model's fields `model` (a JSON record) over its own, computing in float32, and its
    objective `objective` (by class, the run's own where None) with `objective_fields` (their records): what
    a run file states of what the run trains."""
    stated = default.objective if objective is None else ObjectiveConfig(functools.partial(
        registry.objectives[objective]))
    return dataclasses.replace(
        default, model=default.model.with_fields(**{"dtype": "float32", **json.loads(model)}),
        objective=stated.with_fields(**objective_fields))


def windows(corpus, held: bool = False, **settings):
    """The corpus's training store's windows of SEQ tokens in batches of 8 (`presets.lm`), or its
    validation store's where `held`."""
    store = TokenFiles(corpus.val if held else corpus.train)
    chain = store.pipe(presets.lm, None, **{"seq_len": SEQ, "batch": 8, "pack": None, **settings})
    return chain.loading(Loading(workers=0))


def export_tiny_decoder(directory, *, tokenizer="byte", vocab_size=256):
    """A local HF-layout decoder, the way a --pretrained run is pointed at one.

    Exported through `PretrainedDecoder.from_model(...).save`, so the directory has the shape
    a hub repo has: config.json, model.safetensors, the generation_config
    that records which tokenizer its ids come from, and that tokenizer's own
    files whenever it is one that has any.
    """
    from dew.interop import PretrainedDecoder
    from dew.registry import models

    model = models.build("causal_transformer", vocab_size=vocab_size, emb_features=16,
                         num_layers=1, num_heads=2, num_kv_heads=1, mlp_features=32,
                         max_seq_len=SEQ, tie_embeddings=False)
    variables = model.init(jax.random.key(0), jnp.ones((1, 4), jnp.int32))
    PretrainedDecoder.from_model(model, variables, tokenizer=tokenizer).save(str(directory))
    return directory


UNDECLARED = """
import functools
import sys
import types
from test_lm_recipe import Undeclared, pretrained_config
from dew.config import ObjectiveConfig

train, val, steps = sys.argv[1:4]
pretrained_config(types.SimpleNamespace(train=train, val=val), "local/decoder", "--trainer.steps", steps,
                  "--max-new-tokens", "0", "--trainer.name", "undeclared",
                  objective=ObjectiveConfig(functools.partial(Undeclared))).run()
"""
"""A named LM run over the Hub's `local/decoder` whose objective declares no task (`Undeclared`), trained to
the steps named in a process of its own (which reads `HF_ENDPOINT` as it imports the Hub client): the token
corpus's training and validation stores and the steps."""


class Undeclared(LMObjective):
    """An LM objective declaring no task (`task_settings` None), as a research method may: its steps restore
    their trained state, and record no model to rebuild."""

    def task_settings(self) -> None:
        return None


def recipe_run(kind, tokens, *args, model_config="{}", objective=None, objective_fields=MappingProxyType({}),
               default):
    """A run of `kind` from the recipe's command line over `default`, its model and its objective as
    `tiny` states them."""
    return kind.cli([*args, "--trainer.checkpoint-dir", str(Path(tokens.train).parents[1] / "runs"),
                     "--trainer.compilation-cache-dir", "None", "--trainer.multi-host", "False",
                     "--trainer.log-every", "1"],
                    default=tiny(default, model_config, objective, objective_fields))


def pretrained_config(tokens, pretrained, *args, model_config="{}", **fields):
    """An LM run over the `pretrained` checkpoint from the recipe's command line, `fields` its stated
    choices beside its data (a run's `loop`, which no flag states)."""
    return recipe_run(LMRunConfig, tokens, "--pretrained", str(pretrained), *args, model_config=model_config,
                      default=LMRunConfig(data=windows(tokens), validation=windows(tokens, held=True),
                                          pretrained=str(pretrained), **fields))


def test_a_run_whose_steps_declare_no_task_resumes_at_the_commit_its_record_pinned(tmp_path):
    """A named run over a Hub repo whose objective declares no task (its steps record no model to rebuild)
    resumes after the repo's branch has moved past the commit it started at: it reads its source at the
    commit its record pinned, and trains on from its step (row 15536: its source resolved afresh to the
    moved branch's commit, which its resume refused as another source)."""
    import subprocess
    import sys

    from local_hub import LocalHub, hub_environment
    from tool_support import REPO_ROOT

    from dew.checkpoints import Checkpoints

    tokens = write_token_files(tmp_path / "tokens", 40 * SEQ, 8 * SEQ)
    decoder = export_tiny_decoder(tmp_path / "decoder")
    first = {path.name: path for path in decoder.iterdir() if path.is_file()}
    (tmp_path / "README.md").write_text("a later commit on main")
    moved = {**first, "README.md": tmp_path / "README.md"}

    def trained(hub: LocalHub, steps: int) -> None:
        environment = {**hub_environment(hub, tmp_path),
                       "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")])}
        done = subprocess.run([sys.executable, "-c", UNDECLARED, tokens.train, tokens.val, str(steps)],
                              env=environment, capture_output=True, text=True, timeout=900)
        assert done.returncode == 0, done.stderr[-3000:]

    with LocalHub({"local/decoder": first}) as hub:
        pinned = hub.commit("local/decoder")
        trained(hub, 1)
    with LocalHub({"local/decoder": moved}, earlier={"local/decoder": [first]}) as hub:
        assert hub.commit("local/decoder") != pinned
        trained(hub, 2)
    run = Path(tokens.train).parents[1] / "runs" / "undeclared"
    saved = Checkpoints(str(run))
    assert saved.latest == 2 and saved.artifact(2) is None
    assert json.loads((run / "run.json").read_text())["fields"]["pretrained"] == f"local/decoder@{pinned}"


@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
def test_a_pretrained_runs_record_trains_again(tmp_path, lora):
    """A fine-tune's own run.json goes through `dew train` a second time.

    The local checkpoint owns the geometry on both loads. Full fine-tuning
    and LoRA each train a step, then the recorded run resumes to two steps
    through its record set to them (`set_record`). The restored parameters
    move again, so the replay reaches training rather than only parsing.
    Resumed, its objective stops at the end-of-sequence id its source's generation
    config names, as its first step's did, whatever id its previews stop at (row
    15505: built over its own step's model alone, it stopped at none, and the
    trainer refused the resume as another computation).
    """
    from dew.checkpoints import Checkpoints
    from dew.sampling import Sampling

    tokens = write_token_files(tmp_path / "tokens", 40 * SEQ, 8 * SEQ, eos_id=0)
    checkpoint = export_tiny_decoder(tmp_path / "checkpoint")
    generation = checkpoint / "generation_config.json"
    generation.write_text(json.dumps({**json.loads(generation.read_text()), "eos_token_id": 0}))
    adapter = ("--lora.rank", "4", "--lora.modules", "q_proj") if lora else ()
    config = pretrained_config(tokens, checkpoint, "--trainer.steps", "1", "--max-new-tokens", "0",
                               "--trainer.name", "replayed", *adapter,
                               sampling=Sampling(temperature=1.0, eos_token_ids=5))
    state = config.run()
    run = tmp_path / "runs" / "replayed"

    from run_kinds import trained_record

    trained_record(run, {"trainer.steps": "2"})

    saved = Checkpoints(str(run))
    assert saved.latest == 2
    assert [saved.training(step)["eos_token_ids"] for step in (1, 2)] == [[0], [0]]
    after = saved.variables(step=2)["params"]
    assert any(not np.array_equal(np.asarray(before), np.asarray(again))
               for before, again in zip(jax.tree.leaves(state.variables["params"]),
                                         jax.tree.leaves(after), strict=True))


@attending("reference")
def test_a_pretrained_run_trains_a_lora_that_saves_from_the_run_alone(tmp_path):
    """`--pretrained <decoder> --lora.rank 4 --lora.modules q_proj`: the recipe
    binds the adapter to the loaded weights, two steps move every factor and
    leave the base bitwise, and `Pretrained.from_run` rebuilds the adapter
    from the run's own record, so its `adapter.save` writes the files the
    in-process adapter writes, byte for byte."""
    from dew.batch import FROZEN
    from dew.decision import PretrainedDecision
    from dew.interop import Pretrained
    from dew.lora import LoRA

    tokens = write_token_files(tmp_path / "tokens", 40 * SEQ, 8 * SEQ, eos_id=0)
    checkpoint = export_tiny_decoder(tmp_path / "checkpoint")
    lora = ("--lora.rank", "4", "--lora.modules", "q_proj")
    config = pretrained_config(tokens, checkpoint, "--trainer.steps", "2", "--max-new-tokens", "0",
                               "--trainer.name", "lora", *lora)
    assert config.lora == LoRA(rank=4, modules=("q_proj",))

    state = config.run()

    source = Pretrained.load(str(checkpoint), dtype="float32")
    moved = jax.tree_util.tree_leaves_with_path(state.variables["params"])
    assert moved and all(path[-1].key in ("lora_A", "lora_B") for path, _ in moved)
    assert all(bool(jnp.any(leaf)) for path, leaf in moved if path[-1].key == "lora_B")
    for before, after in zip(jax.tree.leaves(source.variables["params"]),
                             jax.tree.leaves(state.variables[FROZEN]), strict=True):
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
    tuned = source.adapt(config.lora, key=config.trainer.key)
    assert tuned.adapter is not None
    tuned.adapter.save(state.variables, tmp_path / "in-process")
    run = Pretrained.from_run(str(tmp_path / "runs" / "lora"))
    assert run.adapter is not None
    run.adapter.save(run.variables, tmp_path / "from-run")
    with pytest.raises(TypeError):
        PretrainedDecision.from_run(str(tmp_path / "runs" / "lora"))
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        assert (tmp_path / "from-run" / name).read_bytes() == (tmp_path / "in-process" / name).read_bytes()


@attending("xla")
def test_a_trained_block_diffusion_tree_saves_back_over_its_source(tmp_path):
    """The SFT trains the per-layer skip scale, which the source declares a
    constant and the objective moves into `params`, so a trained tree and the
    source it came from disagree about where that tensor lives. The tree is
    what is being written, so `source.save(destination)` takes the trained one
    and the model read back out of that directory computes the trained loss.
    The checkpoint is the published layout's own (experts and a vision
    tower): Google's dense text-only model has no published reader, and its
    export is refused (tests/test_block_sft.py)."""
    import optax

    from dew import Trainer
    from dew.batch import thaw
    from dew.interop import Pretrained
    from dew.objectives.base import Step
    from dew.objectives.diffusion.block import BlockDiffusionObjective

    checkpoint = REPO_ROOT / "tests/fixtures/hf/diffusion-gemma-workflow"
    source = Pretrained.load(checkpoint, dtype="float32", max_seq_len=32)
    objective = BlockDiffusionObjective(source.model, prompt_length=4, num_canvases=2,
                                        variables=source.variables)
    rows = 2 * jax.device_count()
    batch = {"text": np.random.default_rng(0).integers(3, 60, (rows, 12)).astype(np.int32)}
    data = Loader(train=lambda partition: iter([batch, batch]), val=None, records=rows, batch=rows)

    state = Trainer(objective, optax.sgd(0.05), key=jax.random.key(0)).fit(data, steps=1, log_every=1)
    source.save(tmp_path / "trained", variables=thaw(state.variables))

    read = Pretrained.load(tmp_path / "trained", dtype="float32", max_seq_len=32)
    restored = BlockDiffusionObjective(read.model, prompt_length=4, num_canvases=2,
                                       variables=read.variables)
    rebuilt = restored.init(jax.random.key(0))
    for wanted, actual in zip(jax.tree.leaves(state.variables), jax.tree.leaves(rebuilt), strict=True):
        np.testing.assert_array_equal(actual, wanted)
    step = Step(step=jnp.asarray(0, jnp.int32), key=jax.random.key(1), ema=None)
    # Each loss one program, not its model's operations dispatched alone (368 compiles, row 8416).
    np.testing.assert_array_equal(jax.jit(restored.scalar_loss)(rebuilt, batch, step)[0],
                                  jax.jit(objective.scalar_loss)(state.variables, batch, step)[0])


def test_a_run_decodes_by_the_tokenizer_its_data_states(tmp_path):
    """A run over ids an HF tokenizer wrote names no tokenizer of its own: it reads the data's, and its record
    names it, which the same command resumes. One it states apart from its data's is refused."""
    written = str(Path(__file__).parent / "fixtures" / "hf" / "qwen38-dense-tiny")
    tokens = write_token_files(tmp_path / "tokens", 40 * SEQ, 8 * SEQ, tokenizer=written)
    run = tiny(LMRunConfig(data=windows(tokens), max_new_tokens=2, trainer=TrainerConfig(
        name="read", checkpoint_dir=str(tmp_path), steps=1, multi_host=False, checkpoint_final=True)),
        '{"emb_features": 16, "num_layers": 1, "num_heads": 2}')
    prepared = run.prepare().run
    assert run.tokenizer is None and isinstance(prepared, LMRunConfig) and prepared.tokenizer == written
    assert int(run.run().step) == 1
    assert LMRunConfig.load(str(tmp_path / "read")).tokenizer == written
    assert int(dataclasses.replace(run, trainer=dataclasses.replace(run.trainer, steps=2)).run().step) == 2
    with pytest.raises(ValueError):
        dataclasses.replace(run, tokenizer="byte").prepare()
