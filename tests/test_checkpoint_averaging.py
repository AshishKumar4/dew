"""Averaged runs (row 1505): runs trained apart from one model average their effective weights in fp32,
any run's (`dew.checkpoints.averaged`): a LoRA run's factors merged into its kernels first and a
partly frozen run's frozen leaves back in its params, two runs' mean float64's rounded once at every
magnitude, subnormals included, a longer running mean on par with a stacked fp32 mean from float64
(check 1) and exact where its runs agree, each run's directory, step and average read recorded, runs
trained under other remat or dropout averaged, and runs of another model refused by the field that
differs."""

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from etils import epath
from model_support import attending
from reference_error import as_given, assert_as_exact
from test_standalone_evaluation import tiny_decoder

from dew.batch import freeze, thaw
from dew.checkpoints import Checkpoints, averaged
from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.lora import Adapter, LoRA, recorded_adapter
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.training import MeshSpec, Trainer

STAGED = MeshSpec(fsdp=2, stage=2)
"""Two pipeline stages beside two fsdp shards, over eight devices: the decoder's two layers one a stage."""

AVERAGE_SEEDS = 8
"""Check 1's declared seeds for three runs' fp32 mean against float64's."""

LOADING = Loading(workers=0, threads=1, read_buffer=1)
TOKENS = jnp.arange(1, 9)[None, :]


def model(**fields) -> CausalTransformer:
    return tiny_decoder(**{"vocab_size": 16, "emb_features": 32, "num_layers": 2, "mlp_features": 64,
                           **fields})


def trained(directory, steps: int, *, adapted: bool, key: int = 0, ema_decay: float | None = None,
            frozen: bool = False, mesh: MeshSpec | None = None, **fields) -> str:
    """A run of `steps` steps from one base's weights, fine-tuned whole, with its first layer frozen, or
    through a LoRA adapter whose factors start alike, its trainer drawing from `key`, over `mesh` (data
    parallel over every device by default), its model's `fields` set over `model`'s, its last step
    checkpointed."""
    base = model(**fields)
    variables = base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))
    if frozen:
        variables = freeze(variables, lambda path: "layers_0" not in path)
    if adapted:
        adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(base, variables, key=1)
        base, variables = adapter.model, adapter.variables
    objective = LMObjective(base, seq_len=8, ema_decay=ema_decay, variables=variables)
    rows = [{"text": (np.arange(9, dtype=np.int32) + index) % 16} for index in range(16)]
    data = compile(Memory(rows).shuffle(key).repeat().batch(8), read="memory", loading=LOADING)
    checkpoints = Checkpoints(str(directory), keep=1)
    Trainer(objective, optax.sgd(0.5), key=key, checkpoints=checkpoints, mesh=mesh or MeshSpec()).fit(
        data, steps=steps, checkpoint_every=steps, log_every=100)
    checkpoints.wait()
    return str(directory)


def weights(run: str, *, ema: bool | None = None):
    """The run's model tree as its loaders read it, a LoRA run's factors merged into their kernels
    (`Adapter.merge`)."""
    from dew.inference.tasks import SavedRun, saved_model

    saved = SavedRun.pinned(run)
    if recorded_adapter(saved_model(saved.record, None).wrappers) is None:
        return thaw(saved.variables(ema=ema))
    adapter = Adapter.from_run(run, ema=ema)
    return adapter.merge(adapter.variables)


@attending("xla")
@pytest.mark.parametrize(("other", "mesh"), [
    ("whole", None), ("frozen", None), pytest.param("whole", STAGED, marks=pytest.mark.mesh(devices=8))],
    ids=["whole", "frozen", "whole-stages"])
def test_a_lora_run_and_a_fine_tune_average_their_effective_weights_as_float64_does(tmp_path, other, mesh):
    """A LoRA run and a whole or partly frozen fine-tune of one base average: the LoRA run's factors
    merged into its kernels first and the frozen leaves back in params, each floating leaf float64's
    mean of the two rounded to fp32, the model record the base's, adapter aside, which applies to the
    mean; each run's directory, step and average read recorded. Runs over two pipeline stages, which
    hold the factors, the base and the weights stacked by stage, checkpoint every layer, so they
    average alike."""
    runs = [trained(tmp_path / "lora", 2, adapted=True, key=1, mesh=mesh),
            trained(tmp_path / other, 1, adapted=False, frozen=other == "frozen", mesh=mesh)]
    average = averaged(runs)
    merged = [weights(run) for run in runs]
    assert jax.tree.structure(average.variables) == jax.tree.structure(merged[1])
    leaves = (jax.tree.leaves(tree) for tree in merged)
    for leaf, one, other in zip(jax.tree.leaves(average.variables), *leaves, strict=True):
        halves = (np.asarray(one, np.float64) + np.asarray(other, np.float64)) / 2
        assert np.asarray(leaf).dtype == np.float32
        assert np.array_equal(np.asarray(leaf), halves.astype(np.float32))
    assert recorded_adapter(average.model.wrappers) is None
    logits = average.model.build().apply(average.variables, TOKENS)
    assert logits.shape == (1, 8, 16) and bool(jnp.all(jnp.isfinite(logits)))
    assert average.runs == ((str(epath.Path(runs[0])), 2, False), (str(epath.Path(runs[1])), 1, False))


@attending("xla")
@pytest.mark.mesh(devices=2)
def test_a_runs_variables_read_onto_the_host_where_jax_opened_no_cpu_backend_and_placed_from_there(
        tmp_path, monkeypatch):
    """A process whose JAX opened no CPU backend (`JAX_PLATFORMS=cuda`) reads a run's variables onto the
    host as the placed read gives them: its first layer frozen (in the store), its average decoded from its
    byte planes, its parameters cast to bfloat16 from their stored float32; its frozen collection alone,
    its parameters unread; and the part of it a reader names. Its uncast host arrays, placed over two fsdp
    shards cast to bfloat16 (`Checkpoints.placed`), land as the placed read of the step lands on that mesh
    (row 14338's review: the read went through a CPU device such a process lacks)."""
    run = trained(tmp_path / "run", 2, adapted=False, ema_decay=0.5, frozen=True)
    checkpoints = Checkpoints(run)
    opened = jax.local_devices

    def local_devices(*args, backend=None, **kwargs):
        if backend == "cpu":
            raise RuntimeError("Unknown backend cpu")
        return opened(*args, backend=backend, **kwargs)

    part = ("frozen", "layers_0", "mlp")
    for asked in ({"ema": True, "param_dtype": jnp.bfloat16}, {"ema": False, "unread": (("params",),)},
                  {"ema": False, "unread": (part,)}):
        read = checkpoints.variables(**asked)
        with monkeypatch.context() as patched:
            patched.setattr(jax, "local_devices", local_devices)
            host = checkpoints.variables(**asked, on_host=True)
        assert jax.tree.structure(host) == jax.tree.structure(read), asked
        for leaf, own in zip(jax.tree.leaves(host), jax.tree.leaves(read), strict=True):
            assert isinstance(leaf, np.ndarray) and leaf.dtype == own.dtype, (asked, leaf.dtype, own.dtype)
            np.testing.assert_array_equal(leaf, np.asarray(own))
    fsdp = MeshSpec(fsdp=2)
    uncast = checkpoints.variables(ema=True, on_host=True)
    assert {leaf.dtype for leaf in jax.tree.leaves(uncast["params"])} == {np.dtype(np.float32)}
    placed = checkpoints.placed(None, uncast, mesh=fsdp, param_dtype=jnp.bfloat16)
    read = checkpoints.variables(ema=True, mesh=fsdp, param_dtype=jnp.bfloat16)
    for leaf, own in zip(jax.tree.leaves(placed), jax.tree.leaves(read), strict=True):
        assert leaf.sharding == own.sharding and leaf.dtype == own.dtype, (leaf.sharding, own.sharding)
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(own))


@attending("xla")
@pytest.mark.parametrize("mesh", [None, pytest.param(STAGED, marks=pytest.mark.mesh(devices=8))],
                         ids=["data", "stages"])
def test_runs_that_agree_average_to_their_own_weights_and_a_runs_average_is_read_where_it_keeps_one(
        tmp_path, mesh):
    """Three runs of the same weights average to those weights exactly; runs that keep an average
    (EMA) average it where `ema` is None, as their loaders read them, and their live weights where it
    is False, the record saying which. A run over two pipeline stages keeps its EMA stacked by stage
    beside its weights and checkpoints every layer of both. Its average reads onto the host as onto a
    device."""
    run = trained(tmp_path / "run", 2, adapted=False, ema_decay=0.5, mesh=mesh)
    from dew.inference.tasks import SavedRun

    # Its average read onto the host (its byte planes decoded over the live weights) as the placed read
    # gives it.
    saved = SavedRun.pinned(run)
    for leaf, own in zip(jax.tree.leaves(saved.variables(ema=True, on_host=True)),
                         jax.tree.leaves(saved.variables(ema=True)), strict=True):
        assert isinstance(leaf, np.ndarray)
        np.testing.assert_array_equal(leaf, np.asarray(own))
    copies = [run, *(shutil.copytree(run, str(tmp_path / f"copy{index}")) for index in range(2))]
    for ema in (None, False):
        average = averaged(copies, ema=ema)
        for leaf, own in zip(jax.tree.leaves(average.variables), jax.tree.leaves(weights(run, ema=ema)),
                             strict=True):
            assert np.array_equal(np.asarray(leaf), np.asarray(own, np.float32))
        assert [read for _, _, read in average.runs] == [ema is None] * 3


@as_given
def running(*leaves) -> np.ndarray:
    """The leaves' running mean as `averaged` takes it, one run after another."""
    from dew.checkpoints.averaging import _taken

    mean = np.asarray(leaves[0], np.float32)
    for count, leaf in enumerate(leaves[1:], start=2):
        mean = _taken(mean, np.asarray(leaf, np.float32), count, "run", "first")
    return mean


def test_a_running_mean_is_on_par_with_a_stacked_one_and_exact_at_the_extremes():
    """Three runs' running mean is on par from float64 with an fp32 stacked mean (check 1) over leaves
    of both signs across six orders of magnitude; repeated maxima stay the maximum and opposite
    extremes meet at zero, where a sum would overflow."""
    def draw(seed):
        rng = np.random.default_rng([0xA7, seed])
        return tuple(rng.standard_normal(64).astype(np.float32) * np.float32(10.0 ** rng.integers(-3, 4))
                     for _ in range(3))

    def stacked(*leaves):
        return jnp.mean(jnp.stack([jnp.asarray(leaf) for leaf in leaves]), axis=0)

    assert_as_exact(running, stacked, draw, "three runs' mean", seeds=AVERAGE_SEEDS)
    biggest = np.float32(np.finfo(np.float32).max)
    assert np.array_equal(running(*[np.full(4, biggest)] * 25), np.full(4, biggest))
    assert np.array_equal(running(np.full(4, -biggest), np.full(4, biggest)), np.zeros(4, np.float32))


def test_two_runs_subnormal_leaves_average_as_float64_rounds_them():
    """Subnormal leaves average as float64's mean rounds them, which a device that flushes subnormals
    would not: two runs' equal leaves to themselves, a pair to its midpoint, and three equal ones to
    themselves."""
    tiny = np.float32(2.0**-140)
    pairs = ((tiny, tiny), (tiny, np.float32(2.0**-139)), (-tiny, np.float32(2.0**-138)),
             (np.float32(2.0**-149), np.float32(0)))
    for one, other in pairs:
        expected = np.float32((np.float64(one) + np.float64(other)) / 2)
        assert running(np.full(3, one), np.full(3, other)).tolist() == [expected] * 3
    assert running(*[np.full(3, tiny)] * 3).tolist() == [tiny] * 3


@attending("xla")
def test_one_run_does_not_average(tmp_path):
    """An average is of two or more runs: a single run is refused."""
    with pytest.raises(ValueError):
        averaged([trained(tmp_path / "run", 1, adapted=False)])


@attending("xla")
def test_runs_trained_under_other_remat_and_dropout_average_and_other_computations_are_refused_by_name(
        tmp_path):
    """Two runs of one model, one recomputing its blocks (`remat`, which the memory plan picks for each
    device and batch) and training under dropout, the other neither, average to float64's mean of their
    weights rounded to fp32: their records differ in fields that say how the model runs or trains alone
    (`dew._records.RUNS`), and the average's record is the first run's. A run that computes another model
    of the same weights' shapes (another head count or norm), another width, or one trained toward another
    masked-diffusion corruption id (`_records.TRAINS`, row 6476) is refused, by the field
    that differs (`registry.computing_differences`), each the one field it differs in. Main refused the
    first pair as another model."""
    first = trained(tmp_path / "planned", 2, adapted=False, remat="minimal", dropout_rate=0.1)
    second = trained(tmp_path / "plain", 1, adapted=False, key=1)
    average = averaged([first, second])
    read = (jax.tree.leaves(weights(run)) for run in (first, second))
    for leaf, one, other in zip(jax.tree.leaves(average.variables), *read, strict=True):
        halves = (np.asarray(one, np.float64) + np.asarray(other, np.float64)) / 2
        assert np.array_equal(np.asarray(leaf), halves.astype(np.float32))
    built = average.model.build()
    assert built.dropout_rate == 0.1 and built.remat is not None
    for name, value in (("num_heads", 4), ("norm_type", "layer"), ("mlp_features", 32), ("mask_token_id", 5)):
        other = trained(tmp_path / name, 1, adapted=False, **{name: value})
        with pytest.raises(ValueError):
            averaged([first, other])


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float8_e4m3fn])
def test_a_narrow_floating_leaf_averages_in_fp32(dtype):
    """A leaf a run keeps in bf16 or float8, as a collection beside the parameters may, is floating
    and averages in fp32, as the parameters do."""
    from dew.checkpoints.averaging import _on_host, _taken

    one, other = (_on_host(jnp.asarray(values, dtype)) for values in ([1, 3], [3, 6]))
    assert one.dtype == np.float32
    assert _taken(one, other, 2, "run", "first").tolist() == [2.0, 4.5]


def test_a_complex_leaf_averages_each_component_and_stays_complex():
    """A complex leaf, as a model of complex parameters keeps, averages its real and imaginary parts
    each as a real leaf does, and stays complex: two runs holding 1+2j average to 1+2j, not 1, and
    1+2j with 3-4j to 2-1j (row 1870, AT-02)."""
    from dew.checkpoints.averaging import _on_host, _taken

    one, other = (_on_host(np.asarray(values, np.complex64))
                  for values in ([1 + 2j, 1 + 2j], [1 + 2j, 3 - 4j]))
    assert one.dtype == np.complex64
    averaged_leaf = _taken(one, other, 2, "run", "first")
    assert averaged_leaf.dtype == np.complex64
    assert averaged_leaf.tolist() == [1 + 2j, 2 - 1j]
    # A complex scalar keeps its shape.
    scalar = _taken(_on_host(np.complex64(1 + 2j)), _on_host(np.complex64(3 - 4j)), 2, "run", "first")
    assert scalar.shape == () and complex(scalar) == 2 - 1j
