"""Layout parity on the meshes that exercise distinct reductions, and a real cache replay."""

import sys

import jax
import pytest
from process_support import REPO_ROOT, relayed, worker_env
from tool_support import load

# Model, placement, paired draws, batches per draw. JEPA pools two draws because a shift-invariant
# key bias has a near-zero gradient whose rounding residue varies between batches.
CASES = [
    ("dense_dpo", "fsdp4", 64, 1),
    ("jepa", "data4_explicit", 128, 2),
    ("looped_gathered", "fsdp4", 64, 1),
    ("looped_gathered", "fsdp2_explicit", 64, 1),
    ("mamba1_packed", "fsdp2_explicit", 8, 1),
    ("mla_dpo", "sequence4", 16, 1),
]


@pytest.fixture(scope="session")
def references(tmp_path_factory):
    """Keep the initializer and one-device draws across a model's placements."""
    tool = load("layout_parity")
    return tool, tool.References(tmp_path_factory.mktemp("layout-draws"), prepare=True, reserve=4 << 30)


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("model", "layout", "seeds", "window"), CASES,
                         ids=[f"{model}-{layout}" for model, layout, *_ in CASES])
def test_each_layout_of_a_model_matches_one_device_or_is_refused(model, layout, seeds, window, references):
    """Check the step's loss, gradients, initialization and FLOP balance against one device."""
    tool, draws = references
    with jax.enable_x64(new_val=True):
        rows = tool.run([model], (layout,), dtype="float32", seeds=seeds, windows=window, mixture={},
                        objective={}, references=draws, speak=lambda line: None, keep=lambda rows: None)
    assert [row["status"] for row in rows] == ["works"], rows
    if (model, layout) == ("looped_gathered", "fsdp4"):
        accumulated_layouts()


def accumulated_layouts():
    """Only active token axes hold partial sums, including packed pairs with two final targets."""
    import optax
    from test_dpo import PAIR
    from test_loop import VOCAB, tiny
    from token_support import repeated_token_batch

    from dew.data.preferences import windows
    from dew.distributed.batches import shard_batch
    from dew.mesh import bound_rules
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.protocols import GATHERED_COPY
    from dew.objectives.lm import LMObjective
    from dew.objectives.rl import DPOObjective
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

    model = tiny(num_layers=3, loop=Loop(2, layers=(0, 2), gathered=True))

    def run(objective, rows, sequence, axes):
        mesh = MeshSpec(fsdp=2, sequence=sequence).build(jax.devices()[:4])
        layout = Layout(min_shard=1, data_axes=axes)
        trainer = Trainer(objective, optax.sgd(.01), key=0, accumulation=2, split=1,
                          mesh=mesh, advanced=TrainerAdvanced(layout=layout))
        state = trainer.place()[0]
        with bound_rules(layout.axis_rules):
            batch = shard_batch(mesh, rows)
        step = trainer.compile(state, batch)
        pending = step(state, batch)[0]
        held = GATHERED_COPY in (pending.compute or {})
        assert int(pending.updates) == 0 and int(step(pending, batch)[0].updates) == 1
        return held

    assert not run(LMObjective(model, 15), next(repeated_token_batch(VOCAB, 8, 16)), 1, ("fsdp",))
    assert run(DPOObjective(model, 16), windows([PAIR] * 4, 17, inputs=32), 2, ())


READ_BACK = "test_each_layout_of_a_model_matches_one_device_or_is_refused and mamba1_packed-fsdp2_explicit"
"""The cell whose step, read back from the persistent compilation cache, deadlocked its devices (row
10128), as pytest selects it."""


def test_a_layouts_step_read_back_from_the_compilation_cache_runs_as_compiled(tmp_path):
    """Load in a new process. Losing collective ordering in the cached thunk deadlocked this layout."""
    cache = tmp_path / "cache"
    suites = ("PYTEST_ADDOPTS", "DEW_TEST_NO_CACHE", "DEW_XLA_CACHE_URL", "DEW_XLA_CACHE_TOKEN")
    environment = {name: value for name, value in worker_env(8).items() if name not in suites}
    environment.update(JAX_COMPILATION_CACHE_DIR=str(cache), JAX_ENABLE_COMPILATION_CACHE="true",
                       XDG_CACHE_HOME=str(tmp_path), PYTHONPATH=f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'tests'}")
    written = []
    for run in ("compiled", "read back"):
        # Owned by the suite: a child that hangs is aborted for its stacks, its output's tail failing it.
        ran = relayed([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                       "tests/test_parallelism_matrix.py", "-k", READ_BACK], environment, timeout=600)
        assert ran.returncode == 0, (run, ran.output[-4000:])
        written.append(sorted(path.name for path in cache.rglob("*-cache")))
    assert written[0] and written[1] == written[0], written
