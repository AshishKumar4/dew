"""Host-owned full-tree transactions: coupling, replay, restart and placement.

Streamed-bank ownership and placement are Dew execution policies; Optax oracles the updates.
"""
import contextlib
import dataclasses
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from placement_parity import assert_same_leaf, layouts_agree, widened_start, x64

from dew.batch import FROZEN, freeze, thaw
from dew.checkpoints import Checkpoints
from dew.data import Loading, Memory
from dew.inference.banks import spread
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_names import group_layers
from dew.objectives.lm import LMObjective
from dew.training import Layout, Trainer

HOST = Layout(host=("variables",), min_shard=1, tolerance=1.)
DEVICE = Layout(min_shard=1, tolerance=1.)


def equal(left, right):
    """`left` and `right` alike leaf for leaf, a typed PRNG key by its key data."""
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(left), jax.tree.leaves(right), strict=True):
        if jnp.issubdtype(a.dtype, jax.dtypes.prng_key):
            a, b = jax.random.key_data(a), jax.random.key_data(b)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=jax.tree_util.keystr(path))


def assert_banked_as_resident(objective, draw, label: str, optimizer: optax.GradientTransformation) -> None:
    """One update by `optimizer` of `objective()` with its variables the CPU's, its frozen leaves banked
    (`HOST`), on par from float64 with the resident stack's (`DEVICE`) over `draw`'s batches (check 1,
    `layouts_agree`): banked execution runs another compiled module than the resident stack's, which XLA
    holds to no common bits. Each state on its stored layers, the host's banks spread back over them
    (`unbanked`). Each run's trainer starts from an objective of its own, as a placement streams the held tree
    into place and the step donates it; each layout's step, compiled by its first trainer a precision, steps
    every later trainer's start (a compile a draw traced the step anew, 13 s of the nested bank's draws)."""
    steps = {}

    def run(layout, batch):
        trainer = Trainer(objective(), optimizer, key=jax.random.key(5),
                          layout=layout)
        state = widened_start(trainer)
        if (key := (layout, x64())) not in steps:
            steps[key] = trainer.compile(state, batch)
        state, *_ = steps[key](state, batch)
        stored = trainer.stored(state)
        return dataclasses.replace(stored, variables={**stored.variables,
                                                      FROZEN: unbanked(stored.variables[FROZEN])})
    layouts_agree(run, draw, label, HOST, DEVICE)


def unbanked(tree):
    """A frozen collection with every run's bank spread back over its layers, as host arrays."""
    return spread(tree, lambda leaf, count: list(np.asarray(leaf)))


@pytest.mark.mesh
@pytest.mark.distributed
def test_companion_pool_uses_one_global_optimizer_reduction(tmp_path):
    from test_multiprocess import run_pool, run_worker
    single = run_worker("host_training", tmp_path / "single.json")
    pool = run_pool("host_training", tmp_path / "pool", 2)
    for result in [single, *pool]:
        assert set(result["compute_devices"]).isdisjoint(result["transaction_devices"])
        assert result["resident"] == result["host"]
        assert result["host"] == single["host"]


# --------------------------------------------------------------------------
# Declared decoder banks: nested owners, shared owners and partial freezing
# --------------------------------------------------------------------------

def updated(objective, batch, layout, *, optimizer=None, checkpoints=None, steps=1):
    """`steps` compiled updates of one objective under one placement, the state on its stored layers
    (`Trainer.stored`: a device layout's one-stage scan holds its runs stacked)."""
    trainer = Trainer(objective, optax.adam(.01) if optimizer is None else optimizer,
                      key=jax.random.key(5), layout=layout, checkpoints=checkpoints)
    state, _, _ = trainer.place()
    step = trainer.compile(state, batch)
    for _ in range(steps):
        state, *_ = step(state, batch)
    return trainer.stored(state)


def tokens(width=9):
    return {"text": jnp.tile(jnp.arange(1, width + 1, dtype=jnp.int32)[None], (jax.device_count(), 1))}


def token_batches(seed):
    """Check 1's draw of a `decoder()` batch: a row a device of nine ids below its vocabulary of 16."""
    rows = np.random.default_rng([0xBA4C, seed]).integers(1, 16, (jax.device_count(), 9))
    return ({"text": rows.astype(np.int32)},)


def decoder(**overrides):
    fields = {"vocab_size": 16, "emb_features": 8, "num_layers": 2, "num_heads": 2,
                  "mlp_features": 16, "max_seq_len": 8}
    return CausalTransformer(**{**fields, **overrides})


def frozen_leaves(state):
    return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf
            in jax.tree_util.tree_leaves_with_path(state.variables[FROZEN])}


def _moments(opt_state) -> optax.ScaleByAdamState:
    """Adam's moments out of the optimizer state, narrowed for the checker."""
    held, _ = jax.tree_util.tree_flatten(
        opt_state, is_leaf=lambda node: isinstance(node, optax.ScaleByAdamState))
    for node in held:
        if isinstance(node, optax.ScaleByAdamState):
            return node
    raise AssertionError("the optimizer state carries no Adam moments")


@pytest.mark.usefixtures("scanned_stacks")
def test_streamed_banks_train_a_mixed_frozen_root_decoder_like_the_resident_stack(tmp_path):
    """Per-layer and per-leaf freezing through one banked decoder.

    Every layer's parameters ride in one bank whatever their ownership, and
    only the canonical moving leaves come back as gradients: the optimizer
    holds those and nothing else, the frozen collection is untouched, and the
    stored names stay `layers_N`.
    """
    def trainable(path):
        return "layers_1" not in path and path[-2:] != ("gate_proj", "kernel")

    model = decoder()
    start = freeze(nn.unbox(LMObjective(model, 8).init(jax.random.key(0))), trainable)

    def objective():
        # A host placement leaves its banks in the held tree's rows, so each
        # trainer starts from its own copy.
        return LMObjective(model, 8, head_chunks=1, variables=jax.tree.map(np.asarray, start),
                           ema_decay=0.999)

    # One Adam for every trainer here: each layout's step compiles once (`Trainer._step_key`).
    adam = optax.adam(.01)
    assert_banked_as_resident(objective, token_batches, "a mixed frozen root decoder's banked update", adam)
    batch = tokens()
    host = updated(objective(), batch, HOST, optimizer=adam)
    initial = frozen_leaves(Trainer(objective(), adam, key=jax.random.key(5),
                                    layout=HOST).place()[0])
    assert initial and frozen_leaves(host).keys() == initial.keys()
    for name, value in frozen_leaves(host).items():
        np.testing.assert_array_equal(value, initial[name], err_msg=name)
    assert sorted(host.variables["params"]) == ["embed_tokens", "layers_0", "norm"]
    # The leaf both rows froze is the run's bank; the leaves only layer 1
    # froze stay its own.
    assert sorted(host.variables[FROZEN]) == ["layers_0_1", "layers_1"]
    assert host.variables[FROZEN]["layers_0_1"]["mlp"]["gate_proj"]["kernel"].shape[0] == 2
    assert jax.tree.structure(_moments(host.opt_state).mu) == jax.tree.structure(host.variables["params"])

    # The EMA tracks the moving collection only, and banked execution reads
    # that partial tree without extending it.
    assert host.ema is not None and FROZEN not in host.ema
    assert jax.tree.structure(host.ema["params"]) == jax.tree.structure(host.variables["params"])
    checkpoints = Checkpoints(str(tmp_path / "mixed"))
    prefix = updated(objective(), batch, HOST, optimizer=adam, checkpoints=checkpoints)
    checkpoints.save(int(prefix.step), prefix, None)
    checkpoints.wait()
    # The restore holds the state in its trainer's form (`TrainState.form`); the saved one is stored.
    restoring = Trainer(objective(), adam, key=jax.random.key(5), layout=HOST,
                        checkpoints=Checkpoints(str(tmp_path / "mixed")))
    equal(prefix, restoring.stored(restoring.place()[0]))
    resumed = updated(objective(), batch, HOST, optimizer=adam,
                      checkpoints=Checkpoints(str(tmp_path / "mixed")))
    equal(resumed, updated(objective(), batch, HOST, optimizer=adam, steps=2))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_cpu_owned_lora_run_loads_through_the_pipeline_in_a_fresh_process(tmp_path):
    """A LoRA run whose frozen base the CPU owns stores it banked; a fresh
    process loads it through `dew.pipeline`: the trained model's record and
    every leaf of the trained state, to the bit, read by its layers' names
    (`stored_layers`: the task holds like layers stacked), so the function the
    run trained; and generates from it. Its logits are no bitwise claim: the
    two compile their stacks apart, two programs XLA holds to no common bits."""
    import json
    import subprocess
    import sys

    from dew.lora import LoRA
    from dew.registry import ModelConfig, to_record

    base = decoder()
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(
        base, nn.unbox(base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))), key=1)
    objective = LMObjective(adapter.model, 8, head_chunks=1, ema_decay=None,
                            variables=jax.tree.map(np.asarray, adapter.variables))
    checkpoints = Checkpoints(str(tmp_path / "run"))
    rows = [{"text": np.arange(1, 10, dtype=np.int32)} for _ in range(8)]
    trainer = Trainer(objective, optax.adam(.01), key=jax.random.key(5),
                      layout=HOST, checkpoints=checkpoints)
    data = Memory(rows).shuffle().repeat().batch(jax.device_count()).read("memory").loading(
        Loading(workers=0))
    state = trainer.fit(data, steps=1, checkpoint_every=1, log_every=100)
    checkpoints.wait()
    assert any(group_layers(name) and len(group_layers(name)) > 1 for name in state.variables[FROZEN])
    held = tmp_path / "held.npz"
    script = "\n".join((
        "import json, dew, jax, numpy as np, jax.numpy as jnp",
        "from dew.nn.backbones.layer_names import stored_layers",
        "from dew.registry import ModelConfig, to_record",
        f"task = dew.pipeline({str(tmp_path / 'run')!r}, ema=False)",
        "leaves = jax.tree_util.tree_leaves_with_path(stored_layers(task.model, task.variables))",
        "saved = {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves}",
        f"np.savez({str(held)!r}, **saved)",
        "tokens = task(jnp.asarray([[1, 2, 3, 4]]), max_new_tokens=2, key=0).tokens",
        "print(json.dumps({'model': to_record(ModelConfig.from_model(task.model), ModelConfig),",
        "                  'tokens': jnp.asarray(tokens).tolist()}))"))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False,
                          env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert done.returncode == 0, done.stderr[-3000:]
    loaded = json.loads(done.stdout.strip().splitlines()[-1])
    assert loaded["model"] == json.loads(json.dumps(to_record(ModelConfig.from_model(objective.model),
                                                              ModelConfig)))
    # The task reads the run's frozen leaves merged into its parameters, as the model reads them (`thaw`).
    trained = {jax.tree_util.keystr(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(
        jax.device_get(thaw({**state.variables, FROZEN: unbanked(state.variables[FROZEN])})))}
    with np.load(held) as stored:
        assert sorted(stored.files) == sorted(trained)
        for name, leaf in trained.items():
            assert_same_leaf(stored[name], np.asarray(leaf), err_msg=name)
    assert np.asarray(loaded["tokens"]).shape[-1] >= 2

    # Each bank is cut into rows where the layout places its layers, in the
    # bank's memory, and released: the read leaves nothing behind but the rows.
    from dew.inference.banks import shape_rows
    from dew.training import MeshSpec

    def live_bytes():
        return sum(array.nbytes for array in jax.live_arrays())

    stored = Checkpoints(str(tmp_path / "run")).stored()["variables"][FROZEN]
    before = live_bytes()
    variables = Checkpoints(str(tmp_path / "run")).variables(ema=False)
    assert live_bytes() - before <= sum(leaf.nbytes for leaf in jax.tree.leaves(variables))
    placed = Layout().shardings(MeshSpec().build(), spread(stored, shape_rows))
    for path, leaf in jax.tree_util.tree_leaves_with_path(variables[FROZEN]):
        wanted = dict(jax.tree_util.tree_leaves_with_path(placed))[path]
        assert leaf.sharding.is_equivalent_to(wanted, leaf.ndim), jax.tree_util.keystr(path)
        assert leaf.sharding.memory_kind == wanted.memory_kind, jax.tree_util.keystr(path)


# --------------------------------------------------------------------------
# Frozen residency: placed once, aliased by every snapshot, streamed into place
# --------------------------------------------------------------------------


def streaming_model(dtype=None) -> CausalTransformer:
    """The decoder `streaming_decoder` trains: four layers computing in `dtype`, its parameters' where None,
    scanned where its test chooses (`scanned_stacks`, row 4074)."""
    return CausalTransformer(vocab_size=256, emb_features=64, num_layers=4, num_heads=2, mlp_features=256,
                             max_seq_len=8, dtype=dtype)


STREAMING_ADAM = optax.adam(.001)
"""The Adam the decoders that are compared with no other run train by (`streaming_decoder`): those that
measure the decoder's needs and those whose fits are refused, so each reads the steps an earlier one
traced."""


def streaming_decoder(layout: Layout | None = None, checkpoints: Checkpoints | None = None,
                      dtype=None, rollout=None, optimizer: optax.GradientTransformation | None = None,
                      split: int | str = "auto", remat: str = "auto") -> Trainer:
    """A decoder of four scanned layers computing in `dtype` (its parameters' where None) trained by Adam
    (`optimizer`, a fresh one where None), whose optimizer state the devices hold beside its parameters,
    laid out as `layout` states, else as its run chooses, checkpointed by `checkpoints`, its batches drawn
    through `rollout` where one is given, its batch read in `split` microbatches where stated, its layers
    recomputed as `remat` states (`FitPolicy.remat`). Each its own
    Adam's, so two decoders key their steps apart
    (`Trainer._step_key`) and a run compared with another traces its own step; decoders handed one Adam
    (`STREAMING_ADAM`, a resumed run's and the run it resumes) key theirs alike and read the steps the
    first traced."""
    return Trainer(LMObjective(streaming_model(dtype), 8, head_chunks=1, ema_decay=None),
                   optax.adam(.001) if optimizer is None else optimizer, key=jax.random.key(6),
                   checkpoints=checkpoints, layout=layout, rollout=rollout,
                   split=split, remat=remat)


def one_planned(layout: Layout | None = None, checkpoints: Checkpoints | None = None) -> Trainer:
    """`streaming_decoder` under one Adam (`STREAMING_ADAM`), its batch read whole and nothing recomputed, as
    stated: a fit on devices short of its step refuses the one plan it holds, where one free to split and to
    recompute searches its whole ladder at every layout it tries (tests/test_plan.py's to hold)."""
    return streaming_decoder(layout, checkpoints, optimizer=STREAMING_ADAM, split=1, remat="none")


def assumed_on_cpu(generation_name: str):
    """A block choosing as on `generation_name`'s devices (`generation.assumed`), its facts that part's, every
    kernel XLA's: the CPU running the run runs none of that part's own."""

    from dew.nn.kernels import generation

    stack = contextlib.ExitStack()
    stack.enter_context(generation.assumed(generation_name))
    stack.enter_context(generation.chosen(attention="xla", rms_norm="xla", swiglu="xla", gemm_epilogue="xla"))
    return stack


def streaming_data():
    rows = [{"text": np.arange(row, row + 9, dtype=np.int32) % 256} for row in range(16)]
    return Memory(rows).repeat().batch(jax.device_count()).read("memory").loading(Loading(workers=0))


@functools.cache
def state_need() -> int:
    """The decoder's state between steps in the given layout, a stand-in H100's bytes (`Layout.validate`'s
    `device_bytes`), which a run weighs as it places it, before it traces a step."""
    from dew.training.ahead import stand_in_gpus

    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), 80 * 2 ** 30):
        roomy = one_planned()
        roomy.place()
    return max(roomy.validation.device_bytes.values())


@functools.cache
def refused_choice(limit: int):
    """The layout choice of a fresh fit on GPUs (the host's CPUs standing in for H100s) of an allocator limit
    of `limit` bytes, which hold no plan of the decoder's step, whether its Adam state stays on them or is
    kept in the host's memory (`Layout(host=("opt_state",))`, whose chunks the commit fetches a CPU's compile
    counts among the step's temporaries) or its parameters are streamed. The fit is refused, having tried its
    optimizer state in the host's memory first (`streaming._spilled_taken`, the commit's fields the state
    holds: no EMA here), and its choice records the field set it tried (`Choice.spilled`)."""
    from model_support import memory_limited_to

    from dew.mesh import LayoutRefused
    from dew.training.ahead import stand_in_gpus
    from dew.training.planning import PlanRefused

    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), memory_limited_to(limit)):
        refused = one_planned()
        with pytest.raises((PlanRefused, LayoutRefused)):
            refused.fit(streaming_data(), steps=1, log_every=100)
    choice = refused.layout_choice
    assert choice is not None and choice.spilled == (("opt_state",),) and not choice.held, choice
    return choice


@functools.cache
def streaming_needs() -> tuple[int, int, int]:
    """The decoder's needs of a stand-in H100's allocator limit (`memory_limited_to`, `stand_in_gpus`) as the
    planner's own checks read them, each a stated limit less the headroom its check found: its state between
    steps in the given layout (`state_need`), which the fit refuses first; the step that
    streams its parameters from the host (its fit check, `Choice.streamed_headroom`), weighed on devices that
    hold the state alone, where no device plan is held to keep (a held plan no datasheet prices, a float32
    step's, compiles no streamed step) and the fit is refused once it has tried its optimizer state in the
    host's memory (`refused_choice`); and the device plan's compiled rung (its plan's probe) on roomy ones."""
    from dew._devices import DEW_SHARE, allocator_limit
    from dew.training.ahead import stand_in_gpus

    roomy_memory = 80 * 2 ** 30
    limit = allocator_limit(roomy_memory, DEW_SHARE)
    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), roomy_memory):
        roomy = one_planned()
        roomy.fit(streaming_data(), steps=1, log_every=100)
    assert roomy.validation is not None
    (fitted,) = [probe for probe in roomy.plan["probes"] if probe["fits"]]
    state = state_need()
    assert max(roomy.validation.device_bytes.values()) == state
    choice = refused_choice(state)
    assert choice.streamed_headroom is not None, choice
    return state, state - choice.streamed_headroom, limit - fitted["headroom"]


def streamed_only() -> int:
    """The allocator limit a stand-in H100 states where the decoder's fresh fit streams its parameters from
    the host, the one plan it holds: midway between what the planner needs of each (`streaming_needs`),
    below the streamed step's need or the state's, whichever is more, above the device plan's rung, at most
    the least its ladder reaches beneath it. Each caller's first fit there asserts that it streams, so a
    change that closes the gap fails there (row 8411: a fit of its own asserted it, the sixth of a test's)."""
    state, streamed, device = streaming_needs()
    below = max(streamed, state)
    assert below < device, (state, streamed, device)
    return (below + device) // 2


@pytest.mark.usefixtures("scanned_stacks")
def test_a_fit_its_devices_hold_only_streamed_trains_as_the_streamed_layout_states(tmp_path):
    """A fresh fit on GPUs (the host's CPUs standing in for H100s, `stand_in_gpus`) that hold the step
    streaming its parameters from the host and not the step keeping the state on them (its Adam state
    beside its parameters) streams, the one plan they hold: it is laid out as `Layout(host=("variables",))`
    is, through the one construction a given layout takes (`Trainer._laid_out`), and trains its steps bit
    for bit as a run given that layout does."""
    from model_support import memory_limited_to

    from dew.training.ahead import stand_in_gpus
    from dew.training.planning import PlanRefused

    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), memory_limited_to(streamed_only())):
        # The chosen run reads the steps the needs' fits traced; the given run, compared with it bit for
        # bit, traces its own.
        chosen = one_planned()
        trained = chosen.fit(streaming_data(), steps=3, log_every=100)
        given = streaming_decoder(Layout(host=("variables",)), split=1, remat="none")
        expected = given.fit(streaming_data(), steps=3, log_every=100)
        # A run that states the device layout, `Layout()` written out, keeps it, refused where its devices
        # do not hold it, never streamed in its place (row 9016: equal to the default, it was read as none
        # stated and streamed).
        stated = one_planned(Layout())
        with pytest.raises(PlanRefused):
            stated.fit(streaming_data(), steps=1, log_every=100)
        # Saved by a run stating the layout the chosen one took, which a resume reads off its checkpoint as it
        # reads a chosen one's (`streaming.resumed_layout`), without a second search of the devices' plans.
        path = str(tmp_path / "run")
        one_planned(Layout(host=("variables",)), Checkpoints(path)).fit(
            streaming_data(), steps=1, checkpoint_every=1, log_every=100)
    # The one plan its devices hold: laid out as the streamed layout states, through its construction.
    assert chosen.layout_choice is not None and chosen.layout_choice.streams, chosen.layout_choice
    assert chosen.host_master and chosen.layout == given.layout, chosen.layout_choice
    assert not stated.host_master
    equal(trained.variables, expected.variables)
    # A restart on a roomy device still uses the saved layout and reads on from the saved batch.
    resumed = one_planned(checkpoints=Checkpoints(path))
    with assumed_on_cpu("sm90"), stand_in_gpus(jax.devices("cpu"), 80 * 2 ** 30):
        continued = resumed.fit(streaming_data(), steps=3, log_every=100)
    assert resumed.host_master and resumed.layout_choice.resumed
    equal(continued.variables, trained.variables)


@pytest.mark.distributed
def test_a_streamed_step_one_process_cannot_compile_leaves_every_process_on_the_devices_plan(tmp_path):
    """Two processes choosing a fresh run's layout, both weighing the streamed step (their hosts' memory
    stated fast), its compile refused for memory on one (as XLA refuses a step it cannot hold), agree that
    the devices do not hold it, as a plan's candidates agree: neither waits on the other, and both keep the
    devices' plan."""
    from test_multiprocess import run_pool

    reports = run_pool("streamed_refused", tmp_path / "pool", 2, timeout=900)
    assert [report["priced"] for report in reports] == [1, 1], reports
    assert [report["streams"] for report in reports] == [False, False], reports
    assert [report["choice"]["fits"] for report in reports] == [False, False], reports
