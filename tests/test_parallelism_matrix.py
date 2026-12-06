"""Every model family on every objective class it takes, split by the layouts
that split it differently, against one device on the eight-device CPU mesh.

Each cell is one layout of one model, judged by the layout tool's check 1
(tools/layout_parity.py's `run` over the model's draws, `judged`): over
`SEEDS` draws of its global batch, each layout's first-step loss and
gradient leaves are as near the step computed in float64 as one device's are,
within PARITY, and its FLOPs are an even split; or the cell is refused by
design for the reason REFUSED gives. A supported cell that refuses,
mismatches or is inconclusive fails, and so does a refused cell that runs, so
a refusal is never read as a pass and a lifted one is never left unclaimed.
Each model's seeds are `seeds_for` paired over its layouts, its largest
(armada vq-layout-size, 11-06). A model whose draws take past a task's target
whole runs its cells as armada's map tasks and a judge (`check1_shards`), its
seeds its mark's. Every cell of one task shares its model's reference draws,
kept on disk under their content (`layout_parity.References`). The models are
the tool's zoo, sized so every layout divides them. Each row lists the layouts
that split its model in a way no other row covers: a pair's second axis, a
packed or masked column under a sequence split, a bidirectional exchange, a
vision tower beside a pipelined decoder, a tensor or sequence axis over
experts, a norm's statistics over groups of a split width, an attention gate
of its own projection over split heads, and a data axis Explicit
(`MeshSpec.explicit`), alone and beside fsdp, wherever an operation is placed
from its rows rather than its operands: the embedding's gather and
scatter-add, GRPO's shifted scores, MDLM's mask draw, Mamba-1's and Mamba-2's
states and conv histories, unpatchify, JEPA's repeat and covariance, and a
vision tower's placed slots.

The tool draws every parameter an initializer leaves all zeros, so a
DiT's zeroed output and modulations do not hide the layers above them
from the first step's gradient (2 of its 70 leaves were judged before).
Every layout's step starts from one device's initial state; a layout's own
draw of it, split over its mesh, is another program, which each model's
first layout of every split of its parameters holds to one device's draw by
check 1 (`layout_parity.held_draw`, docs/design/testing.md's Layout
invariance).

A layout's data axis takes the devices its other axes leave, so on eight
devices every pipeline below splits the rows over data. The rows of
CELLS_ON_FOUR run on four of the eight, where four stages, or two beside a
sequence axis of two, leave no axis for the rows: every device holds all of
them."""

import sys

import jax
import pytest
from process_support import REPO_ROOT, relayed, worker_env
from tool_support import load
from witnessed import witnessed

CELLS: dict[str, tuple[str, ...]] = {
    "dense_sft": ("fsdp4", "tensor2_sequence2"),
    "looped_gathered": ("fsdp4", "fsdp2_explicit"),
    "dense_dpo": ("fsdp4", "sequence4"),
    "dense_mdlm": ("sequence4", "fsdp2_tensor2", "fsdp2_explicit"),
    "grouped": ("fsdp2_tensor2",),
    "gated": ("tensor4",),
    "moe_exchange": ("expert4", "expert2_fsdp2"),
    "mla_dpo": ("fsdp4", "sequence4"),
    "hybrid_sft": ("sequence4", "stage4", "data4_explicit"),
    "routed_tail": ("stage4",),
    "shared_tail": ("stage2_fsdp2",),
    "mamba1_packed": ("fsdp2_explicit",),
    "dense_packed": ("sequence4",),
    "rigel_packed": ("sequence4",),
    "mmdit": ("tensor4", "fsdp2_tensor2"),
    "dit": ("sequence4", "tensor4", "fsdp2_explicit"),
    "jepa": ("fsdp4", "sequence4", "tensor4", "data4_explicit"),
    "multimodal": ("sequence4", "stage4", "data4_explicit"),
}
CELLS_ON_FOUR: dict[str, tuple[str, ...]] = {
    "dense": ("stage4", "stage2_sequence2"),
}
REFUSED: dict[tuple[str, str], str] = {
    ("hybrid_sft", "stage4"): "its four layers alternate two kinds, so no run of four repeats one layer",
}
"""The cells refused by design, each with its reason."""


SEEDS: dict[str, int] = {
    "dense_sft": 128, "looped_gathered": 64,
    "dense_dpo": 64, "dense_mdlm": 128, "grouped": 64, "gated": 64, "moe_exchange": 64,
    "mla_dpo": 16, "hybrid_sft": 128, "shared_tail": 32, "mamba1_packed": 8, "dense_packed": 32,
    "rigel_packed": 128, "mmdit": 8, "dit": 8, "jepa": 128, "multimodal": 64, "dense": 64,
}
"""Each model's declared check-1 seeds whose cells run whole in one task: the largest of its layouts'
`seeds_for` paired (armada vq-layout-size, 11-06). The sharded models' seeds are their marks'."""

WINDOWS: dict[str, int] = {"jepa": 2}
"""The models whose check-1 draws are each a window of consecutive draws judged as one (`over_windows`, the
gate's remedy for a heavy-tailed site): JEPA's predictor attention's key bias, whose gradient softmax's shift
invariance makes zero, its float64 truth a rounding residue that moves draw to draw, so a worst row over its
own size is rounding noise over a residue near zero on some draws; over a window its size is its residues'
RMS (row 15435)."""


@pytest.fixture(scope="session")
def references(tmp_path_factory):
    """The layout tool this task's cells run and the reference draws its cells share, each kept on disk
    under its content (`layout_parity._cache_name`) when first computed, while the disk keeps 4 GiB free,
    and read back by every later cell of its model. Its tool module is the one each test runs: the states
    the tool holds in a process (`_initial`) live in that module, and `load` executes its file afresh, so a
    cell that loaded its own would rebuild its model's initial state, where its task's first cell of the
    model built it."""
    tool = load("layout_parity")
    return tool, tool.References(tmp_path_factory.mktemp("layout-draws"), prepare=True, reserve=4 << 30)


def cells(*models: str) -> list[tuple[str, str, int | None]]:
    """The cells of `models` (every model's by default) as a test's arguments, their layouts on every
    device but CELLS_ON_FOUR's, on four."""
    return [(model, layout, devices)
            for table, devices in ((CELLS, None), (CELLS_ON_FOUR, 4))
            for model, layouts in sorted(table.items()) for layout in layouts
            if not models or model in models]


def named(cases) -> list[str]:
    """Each cell's test id: its model and layout, on four where it runs there."""
    return [f"{model}-{layout}" + ("-on-four" if devices else "") for model, layout, devices in cases]


def statuses(rows):
    """The rows' statuses, with what explains each, whole, where an assertion shows them."""
    shown = ("layout", "status", "flops_ratio", "flops_bound", "reason", "error")
    return [row["status"] for row in rows], "\n".join(
        " ".join(f"{key}={row.get(key)}" for key in shown) for row in rows)


def assert_matches_one_device(model, layout, devices, references, seeds: int, window: int = 1):
    """A cell of the matrix: `layout`'s first step on `model` over `seeds` draws (each a `window` of
    consecutive draws) on par with one device's (check 1, `layout_parity.judged`) and its FLOPs an even
    split, or refused for the reason REFUSED gives."""
    tool, draws = references
    with jax.enable_x64(new_val=True):
        rows = tool.run([model], (layout,), dtype="float32", seeds=seeds, windows=window, mixture={},
                        objective={}, references=draws, speak=lambda line: None, keep=lambda rows: None,
                        devices=devices)
    found, shown = statuses(rows)
    assert found == ["refused" if (model, layout) in REFUSED else "works"], shown


UNSHARDED = [case.values for case in witnessed(
    [pytest.param(*cell, id=name) for cell, name in zip(cells(*SEEDS), named(cells(*SEEDS)), strict=True)],
    ("dense_dpo-fsdp4", "mla_dpo-sequence4", "jepa-data4_explicit", "mamba1_packed-fsdp2_explicit",
     "looped_gathered-fsdp4", "looped_gathered-fsdp2_explicit"))]
"""The cells that went red in CI (Nov 6 to Dec 3; `witnessed`): of the DPO decoders' event, in which both
decoders went red on fsdp and on sequence layouts together, one cell of each decoder and each layout; the
JEPA encoder's data cell, red on its own; and the packed Mamba's cell whose step read back from the
compilation cache deadlocked (`READ_BACK`, row 10128). And a looped decoder's passes reading their block
gathered (`Loop.gathered`, row 15418), each layer's gradients summed over its passes before their one
reduction, on par with one device under the axes that split them, as no other test of it holds."""


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("model", "layout", "devices"), UNSHARDED, ids=named(UNSHARDED))
def test_each_layout_of_a_model_matches_one_device_or_is_refused(model, layout, devices, references):
    """Each layout's first step on par with one device's over its model's SEEDS draws (check 1), its FLOPs
    an even split, or refused for the reason REFUSED gives."""
    assert_matches_one_device(model, layout, devices, references, SEEDS[model], WINDOWS.get(model, 1))


READ_BACK = "test_each_layout_of_a_model_matches_one_device_or_is_refused and mamba1_packed-fsdp2_explicit"
"""The cell whose step, read back from the persistent compilation cache, deadlocked its devices (row
10128), as pytest selects it."""


def test_a_layouts_step_read_back_from_the_compilation_cache_runs_as_compiled(tmp_path):
    """A packed Mamba's step on two fsdp devices of eight placed explicitly, its matrix cell (`READ_BACK`),
    run in a fresh process that compiles it into a persistent compilation cache and in another that reads it
    back, passes in each, the second compiling nothing the first did not. Read back on jax 0.12.0.1.post114,
    XLA:CPU's thunk deserializer gave each nested thunk sequence collective resources of its own, losing
    every edge that ordered a while loop against the collectives beside it (417 of the step's 13,359), and its
    devices waited on each other until XLA aborted them (rendezvous.cc:161; CI group 22/46, 22 aborts in 46
    runs; this cell read back aborted 2 of 2 at post114, its tool run alone none). Each process is its own,
    the suite's shared cache and options left out, and a hang times out."""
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
