"""Trained source-format exports of the masked-diffusion decoder families.

`Pretrained.load` binds every tensor of a LLaDA or Dream checkpoint to the
leaf it loaded into, so a trained model writes back into the source's own
tensor names beside the config it came with rather than a config derived
from the built model. These cases run that path end to end on the committed
tiny checkpoints: one real `Trainer` step of plain SGD under
`MaskedDiffusionObjective` started from the loaded weights,
`Pretrained.save`, then the export read back by `Pretrained.load` and by
transformers 5.16.1 on the same ids.

tools/masked_diffusion_export_reference.py owns the pipeline and prints the
numbers:

    JAX_PLATFORMS=cpu PYTHONPATH=src python tools/masked_diffusion_export_reference.py

Observed on CPU in fp32 over the trained export, every position's argmax
equal (the tests hold the export's read by check 1):

| family | source tensors | logit magnitude | max abs logit difference |
| ------ | -------------- | --------------- | ------------------------ |
| llada  |             21 |            0.89 |                  6.9e-07 |
| dream  |             27 |            4.86 |                  3.3e-06 |

transformers 5.16.1 carries no LLaDA or Dream class; both releases ship
remote code. It carries the block each of them is, so the reference is stock
`LlamaForCausalLM` for LLaDA and `Qwen2ForCausalLM` for Dream over the
export's own tensors, run with an all-visible 4-D mask for the bidirectional
reading both releases hard-code. LLaDA's tensors are renamed onto the llama
layout for that load; Dream's already are the qwen2 layout. The reference's
loading report has to name no missing, unexpected or mismatched tensor.
"""

from pathlib import Path

import jax
import numpy as np
import pytest
from interop_support import token_draw
from model_support import attending, cached_round_trips
from reference_error import as_given, assert_as_exact

from dew.data import Memory
from dew.data.compile import compile
from dew.data.pipeline import Pipeline
from dew.interop import Pretrained
from tools import masked_diffusion_export_reference as tool
from tools.decoder_export_reference import logits

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "hf"
CASES = {case.name: case for case in tool.CASES}
EXPORT_SEEDS = {"llada": 8, "dream": 8}
"""Each family's check-1 seeds over its trained export's read (`test_transformers_reads_the_trained_export`),
sized by `seeds_for` paired with Dew's forward."""


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    return tmp_path_factory.mktemp("masked-diffusion-export")


@pytest.fixture(scope="module")
def trips(workspace):
    """Each family trained and exported once, shared by every case here."""
    return cached_round_trips(tool.round_trip, CASES, workspace)


@pytest.fixture(params=list(CASES), ids=list(CASES))
def trip(request, trips):
    return trips(request.param)


def test_transformers_reads_the_trained_export(trip, workspace):
    """The export is a complete checkpoint for the reference implementation: nothing missing,
    unexpected or mismatched, the same argmax on the fixture's ids, and Dew's logits over the trained
    weights on par with the reference's read of the export over ids drawn in the fixture's range
    (check 1), the truth that read in float64."""
    assert dict(trip.report) == {"missing_keys": [], "unexpected_keys": [],
                                 "mismatched_keys": [], "error_msgs": []}
    assert np.array_equal(np.argmax(trip.theirs, -1), np.argmax(trip.ours, -1))
    forward = jax.jit(trip.source.model.apply)
    ids = np.asarray(trip.ids)
    label = f"{trip.case.name}'s trained export"
    reference, truth = (tool.reference_forward(trip.case, trip.export, workspace, wide=wide)[0]
                        for wide in (False, True))
    assert_as_exact(as_given(lambda tokens: np.asarray(forward(trip.trained, tokens), np.float64)),
                    as_given(reference), token_draw(0xDE1, int(ids.max()) + 1, ids.shape, low=int(ids.min())),
                    label, seeds=EXPORT_SEEDS[trip.case.name], truth_fn=as_given(truth))


@attending("reference")
@pytest.mark.parametrize("fixture", ["llada-tiny", "dream-tiny"])
def test_a_masked_diffusion_run_exports_and_reloads_as_a_masked_decoder(fixture, tmp_path):
    """A run of `MaskedDiffusionObjective` from a loaded checkpoint, read back
    by `Pretrained.from_run`, is a masked decoder by the run's objective; its
    export in the family its model derives is one by the export's own config,
    which `Pretrained.load` reads to the run's trained logits and to the run's own
    masked process, solver, steps and block."""
    import math

    import grain.python as grain
    import optax

    from dew.checkpoints import Checkpoints
    from dew.data import Loading
    from dew.diffusion.discrete import MDLM
    from dew.interop import PretrainedMaskedDecoder
    from dew.objectives.diffusion.masked import MaskedDiffusionObjective
    from dew.training import Trainer

    source = Pretrained.load(str(FIXTURES / fixture), dtype="float32")
    ids = np.load(FIXTURES / fixture / "input_ids.npy")
    objective = MaskedDiffusionObjective(source.model, MDLM(mask_id=source.model.mask_token_id)(),
                                         int(ids.shape[1]), ema_decay=None, variables=source.variables)
    count = math.lcm(int(ids.shape[0]), jax.device_count())
    rows = [{"text": row} for row in np.concatenate([ids] * (count // int(ids.shape[0])))]
    data = compile(Pipeline(Memory(grain.MapDataset.source(rows))).repeat().batch(count), read="indexed",
        loading=Loading(workers=0))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    state = Trainer(objective, optax.sgd(1.0), key=jax.random.key(0), checkpoints=checkpoints).fit(
        data, steps=1, checkpoint_every=1)
    checkpoints.wait()

    exported = Pretrained.from_run(tmp_path / "run")
    exported.save(tmp_path / "export")
    reloaded = Pretrained.load(str(tmp_path / "export"), dtype="float32")

    assert isinstance(exported, PretrainedMaskedDecoder) and isinstance(reloaded, PretrainedMaskedDecoder)
    assert reloaded.model.mask_token_id == source.model.mask_token_id
    np.testing.assert_array_equal(logits(reloaded, reloaded.variables, ids),
                                  logits(source, state.variables, ids))

    # The export generates with the run's response budget, through no KV cache.
    from dew.inference.tasks import MaskedGeneration

    task, saved = reloaded.text_generation(), MaskedGeneration.from_run(str(tmp_path / "run"))
    assert (task.max_new_tokens, task.pad_token_id) == (saved.max_new_tokens, saved.pad_token_id)
    # The run's own walk, which the export writes beside its config (row 4314).
    assert (task.process, task.solver, task.steps, task.block) == (saved.process, saved.solver, saved.steps,
                                                                   saved.block)
    assert task.max_new_tokens == int(ids.shape[1])
    assert task(ids[:1, :4], 4, key=0).tokens.shape[-1] == 8


@pytest.mark.parametrize("named", [None, 4], ids=["unnamed", "named by its model"])
def test_a_masked_run_of_a_family_stating_no_mask_loads_as_its_release_reads(named, tmp_path, monkeypatch):
    """ModernBERT's config states no mask id, so a masked run over it, a masked decoder by its objective
    (`from_run`), exports a release that reads as a plain decoder, whether or not its model names the id: its
    directory loads as that kind, and as the other is refused before anything is exported."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.data import Loading
    from dew.diffusion.discrete import MDLM
    from dew.interop import PretrainedDecoder, PretrainedMaskedDecoder
    from dew.interop.saved_sources import RELEASES
    from dew.objectives.diffusion.masked import MaskedDiffusionObjective
    from dew.training import Trainer

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = Pretrained.load(FIXTURES / "modernbert-tiny", dtype="float32")
    objective = MaskedDiffusionObjective(source.model.clone(mask_token_id=named), MDLM(mask_id=4)(), 16,
                                         ema_decay=None, variables=source.variables)
    rows = {"text": np.random.default_rng(0).integers(5, 64, (jax.device_count(), 16))}
    data = compile(Pipeline(Memory(rows)).repeat().batch(jax.device_count()), loading=Loading(workers=0))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    Trainer(objective, optax.sgd(1.0), key=jax.random.key(0), checkpoints=checkpoints).fit(
        data, steps=1, checkpoint_every=1)
    checkpoints.wait()
    assert isinstance(Pretrained.from_run(tmp_path / "run"), PretrainedMaskedDecoder)
    with pytest.raises(TypeError):
        PretrainedMaskedDecoder.load(tmp_path / "run")
    assert not (tmp_path / "cache" / "dew" / RELEASES).exists()
    assert isinstance(PretrainedDecoder.load(tmp_path / "run"), PretrainedDecoder)


def test_a_model_runs_release_is_the_kind_its_run_loads_as(tmp_path):
    """The native release of a run saved as its model alone (`dew.inference.models.SavedModel`) loads as the
    kind its run does, though its family's layout, which it is not written in, reads this decoder as a masked
    one: so an export asked for as either kind is refused, or not, before it is written."""
    from dew.inference.tasks import SavedRun
    from dew.interop import PretrainedDecoder
    from dew.interop.saved_sources import saved_source
    from dew.registry import ModelConfig, to_record

    model = Pretrained.load(FIXTURES / "llada-tiny", dtype="float32").model
    run = SavedRun.declared(str(tmp_path), {
        "objective": "jepa", "model": to_record(ModelConfig.from_model(model), ModelConfig)}, 1)
    asked = [saved_source(run, Pretrained, tmp_path, "load", released=released).kind
             for released in (False, True)]
    assert asked == [PretrainedDecoder, PretrainedDecoder]
