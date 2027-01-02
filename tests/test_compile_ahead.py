"""A training step compiled ahead of time for GPUs this CPU host does not have (`dew.training.ahead`).

The step is compiled by XLA's CUDA backend for compile-only GPUs (the `kernel-compile` extra), the
step `fit` would compile on them, and is held to the step the same trainer compiles on this host's
eight CPU devices: the bytes each device reads and writes are the state's and the batch's shares
under one placement, whichever backend compiles it. What it costs and its executable are XLA's own;
a GPU loads and runs the saved executable (TL-*-compile-ahead-881)."""

import contextlib
import dataclasses
import json
import logging
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax
import process_support
import pytest
from kernel_compile import gate_generations
from model_support import TINY_DECODER, attending, memory_limited_to
from token_support import token_rows

from dew._records import listed, record
from dew.nn.sharding import Link
from dew.objectives.lm import LMObjective
from dew.objectives.lm.objective import Samples
from dew.optim import AdamW, OptimConfig
from dew.registry import models
from dew.telemetry.compiles import Compiles
from dew.training import Layout, MeshSpec, Trainer
from dew.training.targets import AheadTarget

VOCAB, SEQ_LEN, BATCH = 96, 16, 8
TINY_SHARD = 256
PREVIEW = Samples([1, 2, 3], 4)
"""A fine-tune's preview: four tokens drawn past a three-token prompt at each evaluation."""


def previewing_fit(validation) -> dict:
    """The fit a fine-tune compiled ahead is asked for and runs (`test_gpu_compile_ahead`): eight steps,
    logged every second, evaluated on `validation` every third and previewed there, saved every third step
    and not past the last."""
    return {"steps": 8, "log_every": 2, "eval_every": 3, "validation": validation, "preview": True,
            "checkpoint_every": 3, "checkpoint_final": False}


def this_gpu() -> tuple[str, int | None, int]:
    """Target the host GPU, including its multiprocessor count and memory limit."""
    from dew.training.ahead import BuildTarget

    own = BuildTarget.of(jax.devices()[:1])
    assert own.memory is not None
    return own.generation, own.multiprocessors, memory_limited_to(own.memory)


def this_gpus(count: int = 1) -> tuple:
    """`count` compile-only GPUs of this GPU's own target (`this_gpu`)."""
    from dew.nn.kernels.generation import compile_only_gpus

    generation, multiprocessors, memory = this_gpu()
    return compile_only_gpus(generation, count, memory, multiprocessors=multiprocessors)


def this_gpus_ahead(path):
    generation, multiprocessors, memory = this_gpu()
    return AheadTarget(generation=generation, devices=1, path=str(path), capacity_gib=memory / 2**30,
                       multiprocessors=multiprocessors)


def gpus(generation: str, count: int = 1, limit: int = 2**36) -> tuple:
    """A compile-only mesh whose allocator limit is the requested byte count."""
    from dew.nn.kernels.generation import compile_only_gpus

    return compile_only_gpus(generation, count, memory_limited_to(limit))


def test_a_compile_only_gpu_of_a_named_part_holds_that_parts_multiprocessors():
    """Compile-only H100s named a PCIe part, no count stated, hold its 114 multiprocessors, where the
    generation's canonical 132 replaced them; stating the canonical count for the part holds that."""
    from dew.nn.kernels.generation import built_target, compile_only_gpus

    part, canonical = built_target("sm90", device_kind="NVIDIA H100 PCIe"), built_target("sm90")
    assert part.multiprocessors != canonical.multiprocessors
    counts = canonical.multiprocessors
    for stated, held in ((None, part.multiprocessors), (counts, counts)):
        device, = compile_only_gpus("sm90", multiprocessors=stated, device_kind="NVIDIA H100 PCIe")
        assert device.core_count == held, (stated, device.core_count)


def fine_tune(mesh, *, ahead=None, width: int | None = None, split=1, remat=None, inspection=None,
              tracker=None, dtype: str | None = None, vocab: int = VOCAB, links=None, samples=None,
              checkpoints=None):
    """A tiny decoder's fine-tuning trainer on `mesh`: its attention the run's kernel (`attending`), its
    preview drawing `samples` where given, saved to `checkpoints`."""
    fields = {**TINY_DECODER, **({} if width is None else {"emb_features": width}),
              **({} if remat is None else {"remat": remat}), **({} if dtype is None else {"dtype": dtype})}
    model = models.build("causal_transformer", vocab_size=vocab, **fields, num_kv_heads=2)
    return Trainer(LMObjective(model, SEQ_LEN, samples=samples), optax.adam(1e-3), key=jax.random.key(0),
                   mesh=mesh, layout=Layout(min_shard=TINY_SHARD), ahead=ahead, inspection=inspection,
                   links=links, split=split, tracker=tracker, checkpoints=checkpoints)


def need_ahead(trainer, rows) -> int:
    """Calibrate the same device plan without compiling an initializer or serializing a throwaway run."""
    from dew.training.ahead import _targeted, step_batch, stepping_whole

    with stepping_whole(), _targeted(trainer, rows, what="step", platforms=(frozenset({"gpu"}),)) as target:
        start = target.start
        trainer._compiled_plan(start.abstract, step_batch(trainer, rows), None, placed=start.placed_variables)
        return trainer.plan["pool"]["limit"] - trainer.plan["probes"][0]["headroom"]


@pytest.mark.parametrize("split", [1, 2])
def test_a_gathered_loops_step_reduces_each_vectors_gradient_once_whatever_its_passes(split):
    """A looped MoE decoder over two compile-only H100s splitting its parameters (FSDP), its block read
    gathered once for its passes (`Loop.gathered`), reduces its vectors' gradients (its norms' scales) as
    often at four passes as at one: each pass's partial left unreduced in its norm's map
    (`weighed_rows.rows_weighed_first`), summed once where the region typed it reduced
    (`sharding.gathered_over`), where each pass all-reduced every norm's scale (row 19914: a K=4 step's f32
    all-reduces 23.6 times a K=1 step's); in an accumulating step of two microbatches too, whose window hands
    the region every matrix (row 20072: its vectors went unread and reduced every pass)."""
    from sharded import between_devices

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.telemetry.trace import collective
    from dew.training.ahead import _targeted, step_batch, stepping_whole

    def reduced(steps: int) -> int:
        # Each reduction of a vector a step runs, an async pair's by its -done, a loop's every trip.
        loop = Loop(steps, layers=(1, 3), step_norm=False, gathered=True, backprop_steps=steps)
        model = CausalTransformer(vocab_size=37, **{**TINY_DECODER, "num_layers": 4}, tie_embeddings=False,
                                  loop=loop, mixture=Mixture(experts=4, top_k=2))
        trainer = Trainer(LMObjective(model, 16), optax.adam(1e-3), key=jax.random.key(0), split=split,
                          mesh=MeshSpec(fsdp=2).build(compile_only_gpus("sm90", 2, 2**36)),
                          layout=Layout(), checkpoints=None, tracker=None)
        rows = token_rows(37, 8, 17)
        with stepping_whole(), _targeted(trainer, rows, what="step", platforms=(frozenset({"gpu"}),)) as at:
            trainer._compiled_plan(at.start.abstract, step_batch(trainer, rows), None,
                                   placed=at.start.placed_variables)
        return sum(round(op.runs) * sum(elem == "f32" and len(shape) == 1
                                        for elem, shape in zip(op.arrays, op.shapes, strict=True))
                   for op in between_devices(trainer.executable)
                   if collective(op.op) in ("all-reduce", "reduce-scatter") and not op.op.endswith("-start"))

    once, looped = reduced(1), reduced(4)
    assert once and looped == once, (once, looped)


def test_a_steps_collective_options_reduce_a_scans_stored_gradients_once_after_it():
    """A scan over two compile-only H100s storing each trip's gradient of a replicated f32[4096] weight (rows
    split over the devices: each trip's all-reduced, 64 KiB stacked over its four trips) is reduced once
    after the scan under the step's collective options (`memory.COLLECTIVES`' code motion bound), where XLA's
    default bound of 10 KiB kept an all-reduce a trip inside it (row 16816)."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from sharded import between_devices

    from dew.telemetry.trace import collective
    from dew.training.memory import COLLECTIVES

    mesh = jax.sharding.Mesh(np.array(gpus("sm90", 2)), ("fsdp",))

    def gradients(rows, weight):
        def trip(carry, row):
            return carry, jax.grad(lambda held: jnp.sum(jnp.tanh(row * held)))(weight)
        return jax.lax.scan(trip, 0.0, rows)[1]

    split, whole = NamedSharding(mesh, P(None, "fsdp")), NamedSharding(mesh, P())
    lowered = jax.jit(gradients, in_shardings=(split, whole), out_shardings=whole).lower(
        jax.ShapeDtypeStruct((4, 16, 4096), jnp.float32), jax.ShapeDtypeStruct((4096,), jnp.float32))
    looped = [(op.op, op.runs) for op in between_devices(lowered.compile(dict(COLLECTIVES)))
              if collective(op.op) == "all-reduce" and op.runs > 1]
    assert not looped, looped


def test_a_fit_compiled_ahead_that_saves_compiles_its_saves_programs_with_its_step(tmp_path):
    """A fit compiled ahead by a trainer that saves compiles its saves' check and cut with its step
    (`saved_programs`), more programs than the same fit saving nothing, so the run handed them compiles
    none at its first save (the GPU tier's fine-tune: they compiled there where JAX's cache held none)."""
    from dew.checkpoints import Checkpoints, Keep
    from dew.data.sources.memory import Memory
    from dew.training.ahead import compile_ahead

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    validation = {"val": Memory(token_rows(VOCAB, 2 * BATCH, SEQ_LEN + 1, seed=1)).batch(BATCH)}

    def programs(checkpoints) -> set[str]:
        trainer = fine_tune(MeshSpec().build(gpus("sm80")), samples=PREVIEW, checkpoints=checkpoints)
        fit = {**previewing_fit(validation), "checkpoint_every": 3 if checkpoints else None}
        return set(compile_ahead(trainer, batch, fit=fit).starts)

    saved = programs(Checkpoints(str(tmp_path / "run"), keep=Keep(ranked=False)))
    unsaved = programs(None)
    assert saved > unsaved, (sorted(saved - unsaved), sorted(unsaved - saved))


def test_a_fit_compiling_its_own_programs_compiles_none_on_its_loop_past_its_second_step(tmp_path):
    """A fine-tune compiling its own programs, logged every second step, evaluated, previewed and saved every
    third (`previewing_fit`), compiles nothing on its loop's thread past its second step: its later logs'
    token counts taken from its step counters, its saves' check and cut compiled as its first step ended
    (`Trainer._warmed`), its
    previews' placement of their weights beside its evaluations' programs on the warm-up's thread
    (`_packed_leaf`), as the GPU tier's fine-tune asks of its plain run."""
    import threading

    from dew.checkpoints import Checkpoints, Keep
    from dew.data.sources.memory import Memory
    from dew.training import Inspection, LocalTracker

    loop, heard = threading.current_thread().name, []

    class Heard(LocalTracker):
        def log(self, scalars, step):
            super().log(scalars, step)
            heard.append((step, sum(program.thread == loop for program in compiles.programs
                                    if program.kind == "compiled")))

    with Compiles(None) as compiles:
        run = fine_tune(MeshSpec().build(jax.devices()[:1]), split=2, inspection=Inspection(every=2),
                        dtype="bfloat16", samples=PREVIEW, tracker=Heard(tmp_path / "tracked"),
                        checkpoints=Checkpoints(str(tmp_path / "run"), keep=Keep(ranked=False)))
        data = Memory(token_rows(VOCAB, 4 * BATCH, SEQ_LEN + 1, seed=2)).batch(BATCH)
        validation = {"val": Memory(token_rows(VOCAB, 2 * BATCH, SEQ_LEN + 1, seed=1)).batch(BATCH)}
        run.fit(data, **previewing_fit(validation))
    made = [(program.name, program.where) for program in compiles.programs
            if program.kind == "compiled" and program.thread == loop]
    assert len({count for _, count in heard}) == 1, (heard, made[heard[0][1]:])


EVERY_TEMPLATE_AHEAD = """
import json, sys
import jax
import optax
from token_support import token_rows

from dew.nn.kernels.generation import chosen, routes
from dew.objectives.lm import LMObjective
from dew.registry import models
from dew.training import Layout, MeshSpec, Trainer
from dew.nn.kernels.generation import compile_only_gpus
from dew.training.ahead import compile_ahead

model = models.build(
    "causal_transformer", vocab_size=1024, emb_features=1024, num_layers=2, num_heads=8, num_kv_heads=2,
    head_dim=128, mlp_features=8192, max_seq_len=512, dtype="bfloat16",
    layer_types=("linear_attention", "attention"),
    kinds={"attention": {}, "linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 64,
        "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4}}}},
    mixture={"experts": 4, "top_k": 2, "layers": (1,)})
mesh = MeshSpec(fsdp=2).build(compile_only_gpus(sys.argv[1], 2, 2**36))
trainer = Trainer(LMObjective(model, 512), optax.adam(1e-3), key=jax.random.key(0), mesh=mesh,
                  layout=Layout(min_shard=256))
with routes() as taken, chosen(attention="rime"):
    ahead = compile_ahead(trainer, token_rows(1024, 8, 513))
print(json.dumps({"kernels": sorted({(route.choice, route.kernel) for route in taken})}))
"""
"""A hybrid MoE decoder whose step runs every template, compiled ahead for two compile-only GPUs of a
generation, in a process of its own (`process_support.fresh`): the generation is its argument; it prints
every kernel its routes took."""


@pytest.mark.parametrize("generation", gate_generations(by_facts=True))
def test_a_step_running_every_template_compiles_ahead_over_two_compile_only_gpus(generation):
    """A bf16 hybrid decoder's training step, a gated delta net's layer beside attention and a routed experts'
    feed-forward under RMS norms and SwiGLU, compiled ahead for two compile-only GPUs of `generation` over an
    FSDP mesh: every native route it runs (attention's and the gated delta rule's Rime launches) derives,
    lowers and compiles there, one target per distinct set of issuers and shared memory limit: no
    kernel's own gate composes them under an FSDP mesh in the memory each leaves the others. A derivation, a
    selector or a rewrite that computes a constant eagerly under the step's mesh places it on devices that run
    nothing here and fails the compile ("'Executable' has no 'local_devices'": the balanced tail's walk,
    6be12fce5b1; the algebra's masks, b520fda9c59)."""
    found = process_support.fresh(EVERY_TEMPLATE_AHEAD, generation, platforms="cpu")
    kernels = {tuple(kernel) for kernel in found["kernels"]}
    assert {("attention", "rime"), ("gated_delta_rule", "rime")} <= kernels, kernels


@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize(("target", "compiler"), [
    (AheadTarget("v5e:2x2", 4), "xla"),
    (AheadTarget("sm90", 2, capacity_gib=80.0, platform="rime_cuda"), "rime")], ids=("tpu", "rime"))
def test_a_configured_run_compiles_its_step_ahead_for_absent_devices_with_its_stated_links(
        target, compiler, tmp_path):
    """A run compiles its first step for the compile-only devices its target names, a TPU topology's or the
    GPUs Rime's PJRT plugin makes of a CUDA generation, through the plan a run takes, and writes it as any
    step compiled ahead: what compiled it, its peak and its FLOPs (ledger 2551, row 20732). The links it
    compiles with are the run's own (`diagnostics.links`), which the step records (ledger 2552)."""
    from run_kinds import lm

    from dew.config.lm import LMRunConfig
    from dew.training.ahead import AheadOfTime, CompiledAhead

    runs, path = tmp_path / "runs", tmp_path / "step.dew-aot"
    default = lm(tmp_path, drawn=False)
    assert isinstance(default, LMRunConfig)
    links = {"tensor": {"bytes_per_second": 4.5e11, "flops_per_second": 9.9e14}}
    run = LMRunConfig.cli(["--trainer.name", "ahead", "--trainer.checkpoint-dir", str(runs),
                           "--trainer.steps", "2", "--trainer.mesh.tensor", "2",
                           "--diagnostics.links",
                           json.dumps(links)], default=default)
    with pytest.raises(CompiledAhead) as ended:
        run.lower(dataclasses.replace(target, path=str(path)))
    assert ended.value.code == 0
    saved = AheadOfTime.load(path)
    assert (saved.generation, saved.devices) == (target.generation.split(":")[0], target.devices)
    assert saved.built is not None and saved.built.compiler == compiler
    assert saved.peak_bytes > 0 and saved.flops is not None and saved.flops.hardware > 0
    assert saved.links["tensor"].bytes_per_second == 4.5e11
    assert not runs.exists()


CLOCKED = ["--trainer.examples", "48", "--trainer.eval-every", "3", "--trainer.checkpoint-every", "3",
           "--trainer.multi-host", "False", "--trainer.compilation-cache-dir", "None",
           "--trainer.cooldowns.at", "50%", "--trainer.cooldowns.length", "25%",
           "--optim.lr", "0.001", "optim.schedule:linear"]


def _clocked(tmp_path):
    from run_kinds import decision

    from dew.decision.config import DecisionRunConfig
    from dew.training.ahead import CompiledAhead

    path = tmp_path / "step.dew-aot"
    default = decision(tmp_path, drawn=False)
    args = ["--trainer.checkpoint-dir", str(tmp_path / "runs"), *CLOCKED]
    with pytest.raises(CompiledAhead) as compiled:
        run = DecisionRunConfig.cli(["--trainer.name", "ahead", *args], default=default)
        run.lower(this_gpus_ahead(path))
    handed = DecisionRunConfig.cli(["--trainer.name", "handed", *args, "--trainer.ahead", str(path)],
                                   default=default)
    return compiled.value.ahead, handed


def a_clocked_run_with_a_cooldown_trains_from_its_step_compiled_ahead_compiling_no_other(tmp_path):
    """Train through a cooldown branch and a final partial window from the same compiled step."""
    saved, handed = _clocked(tmp_path)
    with _using_inventory(saved):
        state = handed.run()
    assert int(state.updates) > 0


def a_run_handed_an_untuned_file_by_its_command_compiles_its_own(tmp_path, monkeypatch):
    """A GPU with tuning enabled must reject an offline step built without tuning."""
    from lane_environment import without_flags

    from dew._devices import xla_flag
    from dew.training.ahead import UNTUNED

    flags = without_flags(os.environ.get("XLA_FLAGS", ""), "--xla_gpu_autotune_level")
    monkeypatch.setenv("XLA_FLAGS", flags)
    assert xla_flag("xla_gpu_autotune_level") is None
    built, handed = _clocked(tmp_path)
    assert not built.tuned
    said: list[logging.LogRecord] = []
    heard = logging.Handler(logging.WARNING)
    heard.emit = said.append
    log = logging.getLogger("dew.training.ahead")
    log.addHandler(heard)
    try:
        with Compiles("step") as compiles:
            state = handed.run()
    finally:
        log.removeHandler(heard)
    assert compiles.count >= 1 and int(state.updates) > 0
    assert [record.msg for record in said] == [UNTUNED]


ACCUMULATION_CELLS = [("sm80", "bfloat16"), ("sm90", "float32")]
"""Each generation and each compute dtype once (testing.md's pairwise settings): a bfloat16 step reads
its parameters through narrow copies on a GPU (`dew.training.narrow`), a float32 step reads them whole."""

WIDE_MLP = {**TINY_DECODER, "emb_features": 64, "mlp_features": 2048}
"""A decoder whose parameters, 3.3 MB in float32, dwarf what a row of 16 tokens keeps for its backward:
each buffer of a value a parameter is then larger than one microbatch's activations."""


@pytest.mark.parametrize(("generation", "dtype"), ACCUMULATION_CELLS)
def test_an_accumulating_step_holds_its_gradient_sum_and_no_other_buffer_a_parameter(generation, dtype):
    """A window retains its gradient sum. A second parameter-sized copy or a second sum would
    exceed the measured activation bound, even with room for replay rows and narrow weights."""
    from dew.training.ahead import compile_ahead

    model = models.build("causal_transformer", vocab_size=VOCAB, **WIDE_MLP, num_kv_heads=2, dtype=dtype)

    def ahead(accumulation: int, rows: int):
        trainer = Trainer(LMObjective(model, SEQ_LEN), OptimConfig(optimizer=AdamW(), lr=1e-3),
                          key=jax.random.key(0), mesh=MeshSpec().build(gpus(generation)),
                          layout=Layout(min_shard=TINY_SHARD),
                          accumulation=accumulation, split=1)
        trainer.validate(steps=8)
        return compile_ahead(trainer, token_rows(VOCAB, rows, SEQ_LEN + 1))

    one, window, two_rows = ahead(1, 1), ahead(4, 1), ahead(1, 2)
    shapes = jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((1, SEQ_LEN), jnp.int32))["params"]
    gradient = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(shapes))
    held = 4 * token_rows(VOCAB, 1, SEQ_LEN + 1)["text"].nbytes
    activations = two_rows.temp_bytes - one.temp_bytes
    # The cell can tell: half the sum, a narrow copy's two bytes a parameter, is more than it allows.
    assert 0 < activations < gradient / 2
    # The window's arguments: its gradient sum, and at most a token row a microbatch it holds to replay.
    assert window.argument_bytes - one.argument_bytes <= gradient + held
    # Even a second copy in bf16 would exceed the permitted temporary growth.
    narrow = 2 * sum(leaf.size for leaf in jax.tree.leaves(shapes))
    assert window.temp_bytes - one.temp_bytes < narrow
    # Its whole peak, outputs aliasing no argument: the sum and rows beside the step's, less a narrow copy.
    assert window.peak_bytes - one.peak_bytes < gradient + held + narrow
    (built,) = [window.starts[digest].memory for digest in set(window.starts) - set(one.starts)
                if window.starts[digest].memory.argument == 0]
    assert window.built.memory - one.built.memory <= 2 * built.output + held + narrow


def a_step_compiled_ahead_and_saved_runs_on_its_gpu_in_the_run_s_place(tmp_path):
    """An actual device must verify and run its saved step with the live model's layout."""
    from dew.nn.kernels.generation import chosen
    from dew.state import apart
    from dew.training.ahead import AheadOfTime, compile_ahead, step_batch

    # A step that reads its parameters whole, so its arguments are the placed state's own.
    with chosen(narrow_copies="off"):
        compile_ahead(fine_tune(MeshSpec().build(this_gpus())),
                      token_rows(VOCAB, BATCH, SEQ_LEN + 1)).save(tmp_path / "step.dew-aot")
        run = fine_tune(MeshSpec().build(jax.devices()[:1]))
        batch = step_batch(run, token_rows(VOCAB, BATCH, SEQ_LEN + 1))
        state, _, _ = run.place()
        run.compile(state, batch)
    ahead = AheadOfTime.load(tmp_path / "step.dew-aot")
    assert run.executable is not None
    here = run.executable.memory_analysis()
    assert here is not None
    assert (ahead.argument_bytes, ahead.output_bytes, ahead.alias_bytes) == (
        here.argument_size_in_bytes, here.output_size_in_bytes, here.alias_size_in_bytes)
    shardings, _ = run.executable.input_shardings

    def arguments():
        # Each call takes the state it is handed, so each is handed its own placing of the same one.
        given, _, _ = run.place()
        return jax.device_put((*apart(dataclasses.replace(given, compute=None)), batch, np.int32(0)),
                              shardings)

    theirs, ours = run.executable(*arguments()), ahead.loaded()(*arguments())
    assert jax.tree.structure(ours) == jax.tree.structure(theirs)
    for left, right in zip(jax.tree.leaves(ours), jax.tree.leaves(theirs), strict=True):
        assert (left.shape, left.dtype, left.sharding) == (right.shape, right.dtype, right.sharding)
    moving, *outputs = ours
    np.testing.assert_array_equal(np.asarray(moving.step), np.asarray(theirs[0].step))
    np.testing.assert_array_equal(np.asarray(moving.microstep), np.asarray(theirs[0].microstep))
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(outputs)
               if jnp.issubdtype(leaf.dtype, jnp.floating))
    initial = jax.tree.leaves(state.variables["params"])
    assert any(not np.array_equal(np.asarray(new), np.asarray(old))
               for new, old in zip(jax.tree.leaves(moving.variables["params"]), initial, strict=True))


@contextlib.contextmanager
def _using_inventory(saved, *, inspected=False):
    """The file supplies the step, any sampled variant and the startup programs the run uses."""
    from dew.nn.kernels.options import keeping
    from dew.telemetry.compiles import Costs

    if inspected:
        assert saved.sampled is not None

    class Loads(Costs):
        count_loaded = 0

        def heard(self, kind, duration_secs, metadata, cache=None):
            super().heard(kind, duration_secs, metadata, cache)
            self.count_loaded += kind == "deserialized"

    built = []
    with keeping(lambda program, lowered, executable: built.append(executable)), Loads() as cost:
        yield cost
    required = 1 + int(inspected)
    assert required <= cost.count_loaded <= required + len(saved.starts)
    assert not built


@attending("xla")
def a_run_handed_its_step_compiled_ahead_trains_from_it_on_its_gpu(tmp_path):
    """An actual device must verify and run its saved step with the live model's layout."""
    from dew.nn.kernels.generation import chosen
    from dew.training.ahead import AheadOfTime, compile_ahead

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    with chosen(narrow_copies="off"):
        for name, width in (("step", None), ("wide", 48)):
            compile_ahead(fine_tune(MeshSpec().build(this_gpus()), width=width, split=2),
                          batch).save(tmp_path / f"{name}.dew-aot")
        here = MeshSpec().build(jax.devices()[:1])
        saved = AheadOfTime.load(tmp_path / "step.dew-aot")
        run = fine_tune(here, ahead=saved, split=2)
        initial = jax.tree.leaves(run.initial_state().variables["params"])
        with _using_inventory(saved):
            state = run.fit(batch, steps=2, log_every=1)
        other = fine_tune(here, ahead=AheadOfTime.load(tmp_path / "wide.dew-aot"), split=2)
        with pytest.raises(ValueError):
            other.fit(batch, steps=1, log_every=1)
    first, *_ = listed(record(run.plan, "plan")["probes"], "probes", read=record, what="probes")
    assert int(state.step) == 2 and first["ahead"] is True
    assert any(not np.array_equal(np.asarray(new), np.asarray(old))
               for new, old in zip(jax.tree.leaves(state.variables["params"]), initial, strict=True))


def a_watched_run_handed_its_steps_compiled_ahead_compiles_neither(tmp_path):
    """The inspecting run must load both the sampled and ordinary step."""
    from dew.nn.kernels.generation import chosen
    from dew.training import Inspection
    from dew.training.ahead import AheadOfTime, compile_ahead

    batch, watched = token_rows(VOCAB, BATCH, SEQ_LEN + 1), Inspection(every=1)
    with chosen(narrow_copies="off"):
        compile_ahead(fine_tune(MeshSpec().build(this_gpus()),
                                inspection=watched), batch).save(tmp_path / "step.dew-aot")
        saved = AheadOfTime.load(tmp_path / "step.dew-aot")
        run = fine_tune(MeshSpec().build(jax.devices()[:1]), inspection=watched, ahead=saved)
        with _using_inventory(saved, inspected=True):
            state = run.fit(batch, steps=1, log_every=1)
    first, *_ = listed(record(run.plan, "plan")["probes"], "probes", read=record, what="probes")
    assert int(state.step) == 1 and first["ahead"] is True
    assert "compiled" not in record(first["spent"], "spent")


FAST = {"tensor": Link(1e18, 1e9)}
"""A tensor axis whose link moves a projection's bytes in no time beside its FLOPs: any projection
spreads over it, as over a measured NVLink one may."""


def latent(mesh, *, ahead=None, links=None, checkpoints=None):
    """A decoder of latent attention, whose down projection a tensor axis's link may spread
    (`dew.nn.sharding.down_projection`), trained over `mesh`."""
    from dew.nn.mla import MLAMixer

    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER,
                         mixer=MLAMixer(q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=4,
                                        qk_rope_head_dim=4, v_head_dim=4))
    return Trainer(LMObjective(model, SEQ_LEN), optax.adam(1e-3), key=jax.random.key(0), mesh=mesh,
                   layout=Layout(min_shard=TINY_SHARD), ahead=ahead, links=links,
                   checkpoints=checkpoints)


def a_run_handed_a_step_compiled_ahead_traces_with_the_links_it_was_compiled_with(tmp_path):
    """A two-GPU run and its checkpoint resume both trace with the link from the saved step."""
    from dew.checkpoints import Checkpoints
    from dew.nn.kernels.generation import chosen
    from dew.training.ahead import AheadOfTime, compile_ahead

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    spec, path = MeshSpec(tensor=2), tmp_path / "step.dew-aot"
    here = spec.build(jax.devices()[:2])
    with chosen(narrow_copies="off"):
        target = spec.build(this_gpus(2))
        compile_ahead(latent(target), batch).save(path)
        saved = str(tmp_path / "run")
        run = latent(here, ahead=AheadOfTime.load(path), links=FAST, checkpoints=Checkpoints(saved))
        state = run.fit(batch, steps=2, log_every=1)
        resumed = latent(here, checkpoints=Checkpoints(saved))
        again = resumed.fit(batch, steps=3, log_every=1)
    first, *_ = listed(record(run.plan, "plan")["probes"], "probes", read=record, what="probes")
    assert int(state.step) == 2 and first["ahead"] is True
    assert int(again.step) == 3 and resumed.links["tensor"].bytes_per_second is None


def a_run_takes_the_saved_offline_split_before_loading_its_executable(tmp_path):
    """An offline plan for two microbatches is handed to a live run with its split unpinned. The
    live planner takes the saved split before lowering, so the artifact's program is reused and its
    two donated microbatch calls produce one committed update, not a mismatch or a recompile."""
    from dew.nn.kernels.generation import chosen
    from dew.training.ahead import AheadOfTime, compile_ahead

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    with chosen(narrow_copies="off"):
        target = MeshSpec().build(this_gpus())
        saved = compile_ahead(fine_tune(target, split=2), batch)
        path = tmp_path / "split.dew-aot"
        saved.save(path)
        here = MeshSpec().build(jax.devices()[:1])
        run = fine_tune(here, ahead=AheadOfTime.load(path), split="auto")
        state = run.fit(batch, steps=1, log_every=1)
    plan = record(run.plan, "plan")
    first, *_ = listed(plan["probes"], "probes", read=record, what="probes")
    assert int(state.step) == 1 and int(state.updates) == 1
    assert plan["split"] == 2 and first["ahead"] is True
