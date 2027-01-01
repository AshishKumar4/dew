"""A training step compiled ahead of time for GPUs this CPU host does not have (`dew.training.ahead`).

The step is compiled by XLA's CUDA backend for compile-only GPUs (the `kernel-compile` extra), the
step `fit` would compile on them, and is held to the step the same trainer compiles on this host's
eight CPU devices: the bytes each device reads and writes are the state's and the batch's shares
under one placement, whichever backend compiles it. What it costs and its executable are XLA's own;
a GPU loads and runs the saved executable (TL-*-compile-ahead-881)."""

import contextlib
import dataclasses
import itertools
import json
import logging
import os
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
import process_support
import pytest
from generation_support import COMPILES_ON_CPU
from jax.sharding import NamedSharding
from kernel_compile import gate_generations
from model_support import TINY_DECODER, attending, memory_limited_to
from token_support import token_rows

from dew._devices import CUDA_LOWERINGS
from dew._records import listed, record
from dew.data.pipeline import DeviceStep
from dew.nn.kernels.generation import chosen as attended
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
LADDER_VOCAB = 16384
"""Choose logits large enough to distinguish tiled heads from split batches."""
TILED_VOCAB, TILED_BATCH = 512, 4096
"""Sixteen tiles of tokens separate the full, tiled and offloaded head memory limits."""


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
        return sum(round(op.runs) * sum(len(shape) == 1 for shape in op.shapes)
                   for op in between_devices(trainer.executable)
                   if collective(op.op) in ("all-reduce", "reduce-scatter") and not op.op.endswith("-start")
                   and op.element == "f32")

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



def test_a_fit_compiled_ahead_with_no_tracker_compiles_the_preview_it_asks_for():
    """A fit compiled ahead asking for a preview (`previewing_fit`) compiles its previews' sampling with its
    evaluations' programs though the trainer compiling it holds no tracker, as a run's configuration compiles
    one ahead (`RunConfig.compiled_ahead`), whose tracked run then draws them: more programs than the same
    fit asking for none (row 19793: they compiled on the GPU at the run's first evaluation)."""
    from dew.data.sources.memory import Memory
    from dew.training.ahead import compile_ahead

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    validation = {"val": Memory(token_rows(VOCAB, 2 * BATCH, SEQ_LEN + 1, seed=1)).batch(BATCH)}

    def programs(*, preview: bool) -> set[str]:
        trainer = fine_tune(MeshSpec().build(gpus("sm80")), samples=PREVIEW)
        assert trainer.tracker is None
        fit = {**previewing_fit(validation), "preview": preview}
        return set(compile_ahead(trainer, batch, fit=fit).starts)

    previewed, plain = programs(preview=True), programs(preview=False)
    assert previewed > plain, (sorted(previewed - plain), sorted(plain - previewed))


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


def test_a_fit_planned_ahead_with_no_tracker_reads_a_validation_its_previews_alone_consume():
    """A fit planned ahead (`ahead.fit_plan`) by a trainer holding no tracker, as a run's configuration
    plans one (`RunConfig.compiled_ahead`), over a validation its previews alone consume (an objective of no
    validation loss, no metric: Flow-GRPO's), plans the previews' programs and draws none (row 19829: the
    validation was refused as read by nothing before the plan asked for them)."""
    from dew.data.sources.memory import Memory
    from dew.training.ahead import fit_plan

    class PreviewedAlone(LMObjective):
        @property
        def validation_loss_refusal(self) -> str | None:
            return "its validation previews alone"

    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
    trainer = Trainer(PreviewedAlone(model, SEQ_LEN, samples=PREVIEW), optax.adam(1e-3),
                      key=jax.random.key(0), mesh=MeshSpec().build(gpus("sm80")))
    validation = {"val": Memory(token_rows(VOCAB, 2 * BATCH, SEQ_LEN + 1, seed=1)).batch(BATCH)}
    plan = fit_plan(trainer, token_rows(VOCAB, BATCH, SEQ_LEN + 1),
                    {"steps": 8, "log_every": 2, "eval_every": 3, "validation": validation, "preview": True})
    assert (plan.preview_programs, plan.preview) == (True, False)


def test_a_bfloat16_decoders_step_compiles_ahead_for_an_a100(tmp_path):
    """A custom VJP in the bf16 decoder must not prevent recognition during lowering.

    Row 18761: `rungs.rung_key` skips `Objective.untraced` fields (e.g. non-serializable processors on
    top-level and nested objectives), and `AheadOfTime` records a validated `pretrace_key` so matching live
    compiles skip JAX/Rime/Mosaic tracing while mismatched runs still fall through to `taken`."""
    from dew.objectives.distillation import DistillationObjective
    from dew.training.ahead import compile_ahead
    from dew.training.rungs import rung_key

    mesh = MeshSpec().build(gpus("sm80"))
    trainer = fine_tune(mesh, dtype="bfloat16")
    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    ahead = compile_ahead(trainer, batch)
    assert ahead.starts and ahead.pretrace_key is not None
    # Its programs call no cuDNN, so a run handed it readies no cuDNN handle and it carries no cuDNN probe,
    # whose convolution a compile with no GPU would leave to run time (rows 20332, 20333).
    assert ahead.calls is not None and "__cudnn$conv" not in ahead.calls, ahead.calls

    # `Objective.untraced` (such as a non-serializable processor closure) must not break `rung_key`.
    from dew.nn.inputs import ModelInputs

    class _OpaqueProcessor:
        bos_id: int | None = None

        def __call__(self, text, *, images=None) -> ModelInputs:
            del text, images
            return ModelInputs(tokens=jnp.zeros((1, 1), jnp.int32))

        def decode(self, tokens) -> list[str]:
            del tokens
            return [""]

        def encode(self, text: str, *, specials: bool) -> list[int]:
            del text, specials
            return [0]

        def spelling(self, ids) -> str:
            del ids
            return ""

        def chat(self, messages) -> ModelInputs:
            del messages
            return ModelInputs(tokens=jnp.zeros((1, 1), jnp.int32))

    opaque = _OpaqueProcessor()
    trainer.objective.processor = opaque
    settings = trainer._settings()
    state = trainer._started().abstract
    top_key = rung_key(trainer.objective.program_key(), (state, batch), (1,), mesh, settings.step, "auto",
                       settings=settings)
    assert top_key is not None
    nested_student = fine_tune(mesh, dtype="bfloat16").objective
    nested_student.processor = opaque
    nested_teacher = fine_tune(mesh, dtype="bfloat16").objective
    distill_obj = DistillationObjective(nested_student, nested_teacher)
    distill_settings = dataclasses.replace(settings, objective=distill_obj)
    distill_key = rung_key(distill_obj.program_key(), (state, batch), (1,), mesh, settings.step, "auto",
                           settings=distill_settings)
    assert distill_key is not None
    _check_pretrace_cache_hit(ahead, mesh, batch, tmp_path)


def _beside(peer: Callable[[dict], dict]) -> Callable:
    """`agreed_values`, its round on one step compiled ahead (`StepCompiler._agreed_pretrace_ready`) heard
    beside a process that votes `peer` of this one's vote."""
    from dew._coordination import agreed_values

    def heard(phase, operation, said):
        if phase != "the step compiled ahead":
            return agreed_values(phase, operation, said)
        local = operation()
        vote = said(local)
        return local, [vote, peer(vote)]

    return heard


def _check_pretrace_cache_hit(ahead, mesh, batch, tmp_path) -> None:
    """Row 18761: verify compile-only `portable=True` to live `StepCompiler._try_pretrace_ahead`
    (`handed(ahead)`, `portable=False`) pre-trace key identity, XLA-flag mismatch refusal, and live
    zero-trace AOT cache hit."""
    from dew.distributed.placement import placed_shapes
    from dew.nn.kernels import compiling
    from dew.nn.kernels.generation import assumed, device_target, gpu_target
    from dew.training import compiler as compiler_mod, kept_steps
    from dew.training.ahead import (
        AheadOfTime,
        BuildTarget,
        Executable,
        planned_need,
        pretrace_key_for,
        step_batch,
    )
    from dew.training.distributed import trainer_scope

    archive = tmp_path / "gpu.dew-aot"
    ahead.save(archive)
    saved, ahead = ahead, AheadOfTime.load(archive)
    assert ahead.target == saved.target and ahead.artifact_key() == saved.artifact_key()
    assert not ahead.pretrace_admits(None, devices=list(mesh.devices.flat), has_sampled=False)
    mismatched = {**ahead.pretrace_key, "xla_flags": "--xla_gpu_force_compilation_parallelism=99"}
    assert not ahead.pretrace_admits(mismatched, devices=list(mesh.devices.flat), has_sampled=False)
    assert ahead.target is not None

    # A live run handed the canonical `compile_ahead` (`portable=True`) artifact reaches its load with nothing
    # traced, stopping there alone (compile-only GPU devices have no CUDA client to load it for).
    class _ReachedLoad(Exception):
        pass

    def stop_at_load(self, devices):
        raise _ReachedLoad(tuple(devices))

    def forbid_gpu_trace(*args, **kwargs):
        raise AssertionError("a step the artifact admits before its trace is traced")

    def planned(trainer):
        start = trainer._started()
        return trainer._compiled_plan(start.abstract, step_batch(trainer, batch), None, frontier=False,
                                      placed=start.placed_variables)

    def reaches_its_load(held) -> None:
        live_trainer = fine_tune(mesh, dtype="bfloat16", ahead=held)
        with trainer_scope(live_trainer), pytest.MonkeyPatch.context() as mp:
            mp.setattr(Executable, "loaded", stop_at_load)
            mp.setattr(compiler_mod, "candidate_for", forbid_gpu_trace)
            with pytest.raises(_ReachedLoad):
                planned(live_trainer)

    with assumed(ahead.target, portable=False):
        reaches_its_load(ahead)
    # So does a run started again that finds the step its last process kept (`kept_steps`): a run on its own
    # GPUs, which assumes none, whose other programs have added XLA's picks to its cache since (row 19952).
    own, picks = fine_tune(mesh, dtype="bfloat16"), tmp_path / "picks"
    picks.mkdir()
    with trainer_scope(own), own._compiler.recording_pretrace():
        plan = planned(own)
        start = own._started()
    recorded, links = own._compiler._last_pretrace, own._compiler.links(mesh)
    assert recorded is not None
    with compiling.for_devices(), pytest.MonkeyPatch.context() as mp:
        mp.setenv("XLA_FLAGS", f"{os.environ.get('XLA_FLAGS', '')} "
                               f"--xla_gpu_per_fusion_autotune_cache_dir={picks}")
        kept = kept_steps.packaged(
            plan.executable, {role: program for role, program in plan.inventory() if role != "step"},
            need=planned_need(plan, placed_shapes(start.abstract, start.shardings), mesh.devices.flat[0]),
            key=recorded.key(target=device_target(mesh.devices.flat[0]), mesh=mesh, links=links,
                             split=plan.split),
            plan={**own.plan, "autotuned": True}, links=links, copies=dict(plan.candidate.copies), mesh=mesh)
        (picks / "validation").write_bytes(b"a later program's pick")
        reaches_its_load(kept)
    # It states what its programs need of a GPU, not the pool of the GPU that kept it: a peer whose pool is
    # 4 GiB smaller, which the step fits, loads it as this one does (row 21836).
    here = BuildTarget.of(list(mesh.devices.flat))
    assert kept.built is not None and here.memory is not None
    peer = dataclasses.replace(here, memory=here.memory - (4 << 30))
    assert kept.built.differences(peer) == kept.built.differences(here)

    # Build one shared CPU pre-trace artifact through public `Trainer.fit` (`19002`), verifying
    # observable executable reuse (`reloaded.executable is fit_exe`) across both `compile` and `fit`.
    cpu_mesh = MeshSpec().build(jax.devices("cpu"))
    fit_base = fine_tune(cpu_mesh, dtype="float32")
    with fit_base._compiler.recording_pretrace():
        fit_base.fit(batch, steps=1, log_every=1)
    assert fit_base.executable is not None and fit_base._compiler._last_pretrace is not None
    assert fit_base._shape.decided is not None
    fit_exe = fit_base.executable
    fit_info = fit_base._compiler._last_pretrace
    cpu_devices = list(cpu_mesh.devices.flat)
    cpu_target = gpu_target()
    fit_links = fit_base._compiler.links(cpu_mesh)
    fit_key = pretrace_key_for(
        fit_info.digest, target=cpu_target, devices=cpu_devices, mesh_shape=cpu_mesh.shape,
        links=fit_links, gathered=fit_info.gathered, inspection=fit_info.inspection,
        sampled_passes=fit_info.sampled_passes, staging_sites=fit_info.staging_sites,
        split=fit_base._shape.decided, rung=fit_info.rung, examples=fit_info.examples)
    assert fit_key is not None
    fit_ahead = AheadOfTime(
        cpu_target.generation, len(cpu_devices), dict(cpu_mesh.shape), "synthetic",
        Executable.of(fit_exe, target=cpu_devices), flops=fit_base.step_flops,
        argument_bytes=0, output_bytes=0,
        alias_bytes=0, temp_bytes=0, code_bytes=0, links=dict(fit_links),
        target=cpu_target, plan=fit_base.plan,
        built=BuildTarget.of(cpu_devices), pretrace_key=fit_key, copies=())
    _check_pretrace_fit_and_migration(cpu_mesh, batch, fit_ahead, fit_exe, fit_key, tmp_path)


def _check_pretrace_fit_and_migration(
    cpu_mesh, batch, fit_ahead, fit_exe, fit_key, tmp_path,
) -> None:
    """Rows 18790, 18791, 18795: verify base-produced `AheadOfTime` migration (lacking every field added
    since), multi-process eligibility agreement before deserialization, and zero loss/candidate traces
    through public `Trainer.fit`."""
    import copy
    import pickle

    from dew.training import compiler as compiler_mod
    from dew.training.ahead import AheadOfTime, Executable, step_batch

    # Row 18795: a file saved before these fields were added migrates cleanly.
    legacy = copy.copy(fit_ahead)
    for added in ("pretrace_key", "copies", "commit"):
        object.__delattr__(legacy, added)
    legacy_path = tmp_path / "legacy.dew-aot"
    legacy_path.write_bytes(pickle.dumps(legacy))
    migrated = AheadOfTime.load(legacy_path)
    assert migrated.pretrace_key is None and migrated.copies == ()
    assert migrated.commit is None
    assert migrated.generation == fit_ahead.generation
    broken = copy.copy(fit_ahead)
    object.__delattr__(broken, "plan")
    broken_path = tmp_path / "broken.dew-aot"
    broken_path.write_bytes(pickle.dumps(broken))
    with pytest.raises(ValueError):
        AheadOfTime.load(broken_path)
    # Row 19240: pre-cutover `AheadOfTime` archives (missing `binding_version`) and version-mismatched
    # step/companion/starts archives must fail loudly at `AheadOfTime.load`.
    pre_cutover = copy.copy(fit_ahead)
    object.__delattr__(pre_cutover, "binding_version")
    pre_cutover_path = tmp_path / "pre_cutover.dew-aot"
    pre_cutover_path.write_bytes(pickle.dumps(pre_cutover))
    with pytest.raises(ValueError):
        AheadOfTime.load(pre_cutover_path)
    wrong_ver_path = tmp_path / "wrong_binding_ver.dew-aot"
    dataclasses.replace(fit_ahead, binding_version=99).save(wrong_ver_path)
    with pytest.raises(ValueError):
        AheadOfTime.load(wrong_ver_path)

    # Row 18790 & 18879: when any peer rank disagrees on local pre-trace eligibility (voted inside
    # `agreed_values`), no rank calls `loaded`.
    diverged = fine_tune(cpu_mesh, dtype="float32", ahead=fit_ahead)
    load_attempts = 0

    def forbid_load(self, devices):
        nonlocal load_attempts
        load_attempts += 1
        raise AssertionError("Executable.loaded must not run after peer pretrace disagreement")

    real_agreed_values = compiler_mod.agreed_values

    def peer_local_miss(phase, operation, said):
        if phase != "pre-trace key":  # The round before it agrees on one artifact, which both hold.
            return real_agreed_values(phase, operation, said)
        local = operation()
        return local, [said(local), None]

    def _fit_pretrace(trainer):
        trainer._fit_plan(batch, steps=1, log_every=1)
        state, _, _ = trainer.place()
        return trainer._compiler.pretrace_admit(
            trainer._stepping(), state, step_batch(trainer, batch), state.variables)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(compiler_mod, "agreed_values", peer_local_miss)
        mp.setattr(Executable, "loaded", forbid_load)
        assert _fit_pretrace(diverged) is None
    assert load_attempts == 0 and diverged._compiler.ahead is fit_ahead

    # Row 18790: two ranks holding different compatible AOT artifacts (e.g. splits 1 vs 2) must reject
    # both pre-trace load AND drop the divergent artifact so both ranks take one shared live fallback.
    split_diverged = fine_tune(cpu_mesh, dtype="float32", ahead=fit_ahead)

    def peer_different_split(phase, operation, said):
        if phase != "pre-trace key":
            return real_agreed_values(phase, operation, said)
        local = operation()
        spoken = said(local)
        assert isinstance(spoken, dict) and isinstance(spoken.get("id"), dict)
        other_id = {**spoken["id"], "program": "peer-split-2", "split": 2}
        return local, [spoken, {**spoken, "id": other_id}]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(compiler_mod, "agreed_values", peer_different_split)
        mp.setattr(Executable, "loaded", forbid_load)
        assert _fit_pretrace(split_diverged) is None
    assert load_attempts == 0 and split_diverged._compiler.ahead is None

    # Row 18790: a rank holding a legacy artifact (`pretrace_key=None`) of the same program/split still
    # joins the readiness vote so a peer holding a refreshed artifact never deadlocks, and keeps `ahead`.
    legacy_rank = fine_tune(cpu_mesh, dtype="float32", ahead=migrated)
    legacy_votes: list[object] = []

    def refreshed_peer(vote):
        legacy_votes.append(vote)
        return {**vote, "ready": True}

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(compiler_mod, "agreed_values", _beside(refreshed_peer))
        mp.setattr(Executable, "loaded", forbid_load)
        assert _fit_pretrace(legacy_rank) is None
    assert len(legacy_votes) == 1 and isinstance(legacy_votes[0], dict)
    assert legacy_votes[0]["ready"] is False and legacy_rank._compiler.ahead is migrated
    assert load_attempts == 0
    _check_pretrace_fit_and_rollback(cpu_mesh, batch, fit_ahead, fit_exe, fit_key, tmp_path)


def _check_pretrace_fit_and_rollback(
    cpu_mesh, batch, fit_ahead, fit_exe, fit_key, tmp_path,
) -> None:
    """Rows 18791, 18875, 18876, 18878, 18879, 18989, 18990, 18993, 18994, 19029: verify unplaced/placed
    admission, rung rollback on miss, `examples` budget keying, single-source TPU compiler sealing,
    pre-links rank agreement, `agreed_values` error propagation, content-addressed autotune cache dir,
    cross-host `_handed_ahead` agreement, stateful `b1` horizons, and resume-aware AOT lowering."""
    from dew.training.ahead import Executable, step_batch
    from dew.training.planning import Planned, Room

    # Stale artifact carrying stricter rung settings must not mutate the compiler's base rung on miss.
    stricter_plan = {**record(fit_ahead.plan, "plan"), "narrow": False, "xla_defaults": True}
    stale_ahead = dataclasses.replace(
        fit_ahead, plan=stricter_plan, pretrace_key={**fit_key, "split": 999})
    stale_trainer = fine_tune(cpu_mesh, dtype="float32", ahead=stale_ahead)
    stale_trainer._fit_plan(batch, steps=1, log_every=1)
    stale_state, _, _ = stale_trainer.place()
    before_rung = stale_trainer._compiler.rung_now()
    assert stale_trainer._compiler.pretrace_admit(
        stale_trainer._stepping(), stale_state, step_batch(stale_trainer, batch),
        stale_state.variables) is None
    # Lookup-only miss (mismatched pre-trace key) leaves `ahead` pending for trace-and-verify and keeps
    # the ladder/base rung pristine.
    assert stale_trainer._compiler.ahead is stale_ahead
    assert stale_trainer._compiler.narrow is True and stale_trainer._compiler.xla_defaults is False
    assert stale_trainer._compiler.rung_now() == before_rung
    assert stale_trainer._compiler._base_rung is None and stale_trainer._compiler._resumed_rung is None

    # Resource rejection (unplaced memory refusal on an admitted artifact) retires `ahead` and falls back
    # cleanly to live planning in public `Trainer.fit` without retrying the rejected binary.
    refused_trainer = fine_tune(cpu_mesh, dtype="float32", ahead=fit_ahead)
    real_fits = Planned.fits
    refused_fits = 0

    def refuse_once(self, *args, **kwargs):
        nonlocal refused_fits
        refused_fits += 1
        return Room(fit=False, headroom=-1) if refused_fits == 1 else real_fits(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Executable, "loaded", lambda self, devices: fit_exe)
        mp.setattr(Planned, "fits", refuse_once)
        refused_done = refused_trainer.fit(batch, steps=1, log_every=1)
    assert int(refused_done.step) == 1 and refused_fits >= 1, refused_fits
    assert refused_trainer._compiler.ahead is None and refused_trainer._compiler.unplaced is None
    _check_pretrace_public_fit_zero_traces(cpu_mesh, batch, fit_ahead, fit_exe)
    _check_pretrace_examples_and_tpu(cpu_mesh, batch, fit_ahead)
    _check_pretrace_links_and_errors(cpu_mesh, batch, fit_ahead, fit_exe)
    _check_aot_b1_handed_autotune_and_resume(cpu_mesh, batch, fit_ahead, tmp_path)


def _check_pretrace_examples_and_tpu(cpu_mesh, batch, fit_ahead) -> None:
    """Row 18875: verify changing only `examples` invalidates pre-trace reuse in public
    `Trainer.fit(examples=N)` and delegates TPU seal checks to `_check_pretrace_tpu_seal`."""
    from dew.data import Memory
    from dew.data.pipeline import Pipeline
    from dew.nn.kernels.generation import gpu_target
    from dew.training import compiler as compiler_mod
    from dew.training.ahead import (
        AheadOfTime,
        BuildTarget,
        Executable,
        NotTheStepCompiledAhead,
        pretrace_key_for,
    )

    # Row 18875: build pre-trace artifact from `Trainer.fit(examples=8)` on a streamed Dataset chain
    # (`.read("streamed")` keeps `order_records=None` so `Stepping.shape.examples == 8`) and verify
    # `examples=8` hits with zero `candidate_for` traces while `examples=16` (changing only budget) misses.
    text_rows = np.asarray(batch["text"])
    n_rows = int(text_rows.shape[0])
    dataset = Pipeline(Memory({"text": np.concatenate([text_rows, text_rows], axis=0)})).read(
        "streamed").batch(n_rows)
    ex_trainer = fine_tune(cpu_mesh, dtype="float32")
    with ex_trainer._compiler.recording_pretrace():
        ex_trainer.fit(dataset, examples=n_rows, log_every=1)
    assert ex_trainer.executable is not None and ex_trainer._compiler._last_pretrace is not None
    assert ex_trainer._shape.decided is not None
    ex_info = ex_trainer._compiler._last_pretrace
    assert ex_info.examples == n_rows
    cpu_devices = list(cpu_mesh.devices.flat)
    cpu_target = gpu_target()
    ex_links = ex_trainer._compiler.links(cpu_mesh)
    ex_key = pretrace_key_for(
        ex_info.digest, target=cpu_target, devices=cpu_devices, mesh_shape=cpu_mesh.shape,
        links=ex_links, gathered=ex_info.gathered, inspection=ex_info.inspection,
        sampled_passes=ex_info.sampled_passes, staging_sites=ex_info.staging_sites,
        split=ex_trainer._shape.decided, rung=ex_info.rung, examples=ex_info.examples)
    assert ex_key is not None and ex_key["examples"] == n_rows
    ex_exe = ex_trainer.executable
    ahead_ex = AheadOfTime(
        cpu_target.generation, len(cpu_devices), dict(cpu_mesh.shape), "synthetic-ex",
        Executable.of(ex_exe, target=cpu_devices), flops=ex_trainer.step_flops,
        argument_bytes=0, output_bytes=0,
        alias_bytes=0, temp_bytes=0, code_bytes=0, links=dict(ex_links),
        target=cpu_target, plan=ex_trainer.plan,
        built=BuildTarget.of(cpu_devices), pretrace_key=ex_key, copies=())
    real_cand = compiler_mod.candidate_for

    def run_budget(examples: int, *, expect_mismatch: bool) -> tuple[int, int]:
        traces, loads = 0, 0

        def count_cand(*args, **kwargs):
            nonlocal traces
            traces += 1
            return real_cand(*args, **kwargs)

        def count_load(self, devices):
            nonlocal loads
            loads += 1
            return ex_exe

        runner = fine_tune(cpu_mesh, dtype="float32", ahead=ahead_ex)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(compiler_mod, "candidate_for", count_cand)
            mp.setattr(Executable, "loaded", count_load)
            mp.setattr(AheadOfTime, "derived_for", lambda self, _device: self.target)
            if expect_mismatch:
                with pytest.raises(NotTheStepCompiledAhead):
                    runner.fit(dataset, examples=examples, log_every=1)
            else:
                runner.fit(dataset, examples=examples, log_every=1)
        return traces, loads

    assert run_budget(n_rows, expect_mismatch=False) == (0, 1)
    miss_traces, miss_loads = run_budget(2 * n_rows, expect_mismatch=True)
    assert miss_traces > 0 and miss_loads == 0, (miss_traces, miss_loads)
    _check_pretrace_tpu_seal(cpu_target, fit_ahead)


def _check_pretrace_tpu_seal(cpu_target, fit_ahead) -> None:
    """Rows 18876 & 18994: TPU compiler seal (`dew._builds.tpu_compiler_identity`) lives solely on
    `BuildTarget.tpu_compiler`, probed once per admission across `loaded()`, `taking()`, `taken()`, and
    `pretrace_admits()`."""
    from dew.nn.kernels.generation import compile_only_tpus, tpu_topology
    from dew.training import ahead as ahead_mod
    from dew.training.ahead import BuildTarget, pretrace_key_for

    tpu_devices = compile_only_tpus(tpu_topology("v5e", 1))
    dummy_lowered = jax.jit(lambda x: x).lower(jnp.zeros((), jnp.float32))
    probes = 0
    identity = "libtpu:build-a"

    def probed_identity() -> str | None:
        nonlocal probes
        probes += 1
        return identity

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ahead_mod, "tpu_compiler_identity", probed_identity)
        tpu_built_a = BuildTarget.of(tpu_devices)
        # Its programs load onto the TPUs whatever backend the process lists first (row 20109).
        assert tpu_built_a.own_backend == "tpu"
        assert tpu_built_a.tpu_compiler == "libtpu:build-a"
        probes = 0
        key_a = pretrace_key_for(
            "tpu-digest", target=cpu_target, devices=tpu_devices, mesh_shape={"data": 1}, links={},
            gathered=None, inspection=False, sampled_passes=False, staging_sites=(), split=1, rung={})
        assert key_a is not None and "tpu_compiler" not in key_a and probes == 0
        executable = dataclasses.replace(fit_ahead.executable, device_ids=tuple(d.id for d in tpu_devices))
        tpu_ahead = dataclasses.replace(fit_ahead, executable=executable, built=tpu_built_a,
                                        pretrace_key=key_a, starts={"startup-a": executable})
        assert tpu_ahead.pretrace_admits(key_a, devices=tpu_devices, has_sampled=False) is True
        assert probes == 1, probes
        tpu_ahead.held(tpu_devices)
        identity = "libtpu:build-b"
        mp.setattr(BuildTarget, "own_devices", lambda self: list(tpu_devices))
        mp.setattr(ahead_mod, "_lowered_as", lambda _low, _opt: tpu_ahead.program)
        assert tpu_ahead.pretrace_admits(key_a, devices=tpu_devices, has_sampled=False) is False
        with pytest.raises(ValueError):
            tpu_ahead.loaded()
        with pytest.raises(ValueError):
            tpu_ahead.taken(dummy_lowered, None)
        with tpu_ahead.taking():
            taking_loaders = ahead_mod.options._TAKEN.get()
            assert taking_loaders is not None and "startup-a" in taking_loaders
            with pytest.raises(ValueError):
                taking_loaders["startup-a"]()
        identity = None
        tpu_target = ahead_mod.device_target(tpu_devices[0])
        with pytest.raises(ValueError):
            BuildTarget.built(tpu_target, len(tpu_devices))
        assert BuildTarget.of(tpu_devices).tpu_compiler is None
        assert tpu_ahead.pretrace_admits(key_a, devices=tpu_devices, has_sampled=False) is False
        unsealed = dataclasses.replace(tpu_ahead, built=dataclasses.replace(tpu_built_a, tpu_compiler=None))
        assert unsealed.pretrace_admits(key_a, devices=tpu_devices, has_sampled=False) is False
        with pytest.raises(ValueError):
            tpu_ahead.loaded()
    _check_split_prepare_ahead_and_host_abstract(cpu_target)


class _NoopDeviceStep(DeviceStep):
    """Module-scope `DeviceStep` so `Stepping.step_key` stays keyable for pre-trace AOT admission, telling
    JAX's monitoring of each trace (`STEP_TRACED`)."""

    def __call__(self, batch):
        jax.monitoring.record_event(STEP_TRACED)
        return {**batch, "text": batch["text"]}


STEP_TRACED = "/dew/tests/device_step_traced"


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("devices", [2, 1])
def test_a_split_step_takes_its_prepared_parts_where_their_companion_leaves_them(devices):
    """A step split in two over two FSDP devices, or on one, whose data steps run on the device, its parts
    made once by a companion program (`prepare`). Lowered for a GPU, the companion states where each part lies
    and the step takes its part there (row 21056: neither said, so each compiler laid them for itself), by the
    one lowering that then compiles (rows 21092, 21157: it was traced and lowered again, over a mesh, then on
    one device); compiled here, the two run one after the other."""
    from dew.telemetry.instrumentation import exchanged
    from dew.training._candidates import lowered_for, step_weights

    events: list[str] = []

    def heard(event: str, **_) -> None:
        events.append(event)

    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
    trainer = Trainer(LMObjective(model, 7), optax.sgd(0.1),
                      mesh=MeshSpec(fsdp=devices).build(jax.devices()[:devices]),
                      key=jax.random.key(0), split=2, layout=Layout(min_shard=1))
    trainer.phase_passes.read(((_NoopDeviceStep(),),))
    batch, state = {"text": np.ones((4, 8), np.int32)}, trainer.place()[0]
    jax.monitoring.register_event_listener(heard)
    try:
        programs = dict(lowered_for(trainer._stepping(), trainer.objective, state, batch, "sm100",
                                    narrow=True)[0])
    finally:
        jax.monitoring.unregister_event_listener(heard)
    # Once to read a part's shapes, once for the companion's one lowering.
    assert events.count(STEP_TRACED) == 2
    step, prepare = (programs[name]._lowering.compile_args for name in ("step", "prepare"))
    parts, _ = programs["prepare"].out_tree.unflatten(prepare["out_shardings"])
    # A program's lowering drops the arguments it reads none of.
    taken = dict(zip(sorted(step["kept_var_idx"]), step["in_shardings"], strict=True))
    arguments, _ = programs["step"].in_tree.unflatten(range(programs["step"].in_tree.num_leaves))
    reads = {name: taken[at] for name, at in arguments[3].items() if at in taken}
    assert "text" in reads and all(isinstance(placed, NamedSharding) for placed in reads.values()), reads
    for part in parts:
        assert reads == {name: part[name] for name in reads}, (reads, part)
    stepped, *_ = trainer.compile(state, batch)(state, batch)
    assert int(stepped.step) == 1
    # Its gathers read off its six arguments, its prepared part and admission beside the state's: each a
    # weight's or another value's, none of unknown origin (row 21453: a prepared step's arguments read as
    # unknown, its every gather a weight's to a floor).
    executable = trainer._compiled.planned.executable
    read = exchanged(executable, step_weights(executable))
    assert read is not None and not read.unweighed and (read.gathers or devices == 1), read


def _check_split_prepare_ahead_and_host_abstract(cpu_target) -> None:
    """Rows 18939, 18941, 18949, 18951: verify (1) `split=2` + `DeviceStep` packages, validates, lowers
    (`lowered_for`), and pre-trace-restores `prepare` via `AheadOfTime.load_pretraced` and dispatches
    cleanly with 6-arg step + `prepare`; (2) abstract `_host_run` leaves `window_size` abstract."""
    from dew.training import Layout, MeshSpec, Trainer, compiler as compiler_mod
    from dew.training._candidates import lowered_for
    from dew.training.ahead import AheadOfTime, BuildTarget, Executable, _companion_ahead, pretrace_key_for

    def _model():
        return models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)

    one_mesh = MeshSpec().build(jax.devices()[:1])
    toks = {"text": np.ones((4, 8), np.int32)}
    def restart(batch, make):
        tr = make(None)
        st, _, _ = tr.place()
        with tr._compiler.recording_pretrace():
            planned = tr._compiled_plan(st, batch, None)
        assert planned.prepare is not None and tr._compiler._last_pretrace is not None
        info = tr._compiler._last_pretrace
        devs = list(one_mesh.devices.flat)
        links = tr._compiler.links(one_mesh)
        key = pretrace_key_for(
            info.digest, target=cpu_target, devices=devs, mesh_shape=one_mesh.shape, links=links,
            gathered=info.gathered, inspection=info.inspection, sampled_passes=info.sampled_passes,
            staging_sites=info.staging_sites, split=planned.split, rung=info.rung, examples=info.examples)
        prep_ahead = _companion_ahead(planned.prepare, planned.options, "a prepare companion")
        assert prep_ahead is not None
        ahead_split = AheadOfTime(
            cpu_target.generation, len(devs), dict(one_mesh.shape), "synthetic-split",
            Executable.of(planned.executable, target=devs), flops=tr.step_flops,
            argument_bytes=0, output_bytes=0,
            alias_bytes=0, temp_bytes=0, code_bytes=0, links=dict(links), target=cpu_target, plan=tr.plan,
            built=BuildTarget.of(devs), prepare=prep_ahead, pretrace_key=key, copies=())
        assert ahead_split.pretrace_admits(key, devices=devs, has_sampled=False, has_prepare=True)
        assert not ahead_split.pretrace_admits(key, devices=devs, has_sampled=False, has_prepare=False)
        assert not dataclasses.replace(ahead_split, prepare=None).pretrace_admits(
            key, devices=devs, has_sampled=False, has_prepare=True)

        # Row 18939 + 18941: pre-trace load delegates to `AheadOfTime.load_pretraced`, restores `prepare`,
        # and runs the 6-arg split step without tracing `candidate_for`.
        load_pretraced_calls = 0

        def spy_lp(self, *, devices, has_sampled, has_prepare=False, load_exe=None):
            nonlocal load_pretraced_calls
            load_pretraced_calls += 1
            return {"step": planned.executable, "prepare": planned.prepare.executable}

        runner = make(ahead_split)
        st2, _, _ = runner.place()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(AheadOfTime, "load_pretraced", spy_lp)
            mp.setattr(AheadOfTime, "derived_for", lambda self, _d: self.target)
            mp.setattr(compiler_mod, "candidate_for", lambda *a, **kw: pytest.fail("replanned on restart"))
            step_fn = runner.compile(st2, batch)
        assert load_pretraced_calls == 1
        assert runner._compiled is not None and runner._compiled.prepare_executable is not None
        st2_after, *_ = step_fn(st2, batch)
        assert int(st2_after.step) == 1
        return tr, st, planned, ahead_split

    def train(ahead):
        tr = Trainer(LMObjective(_model(), 7), optax.sgd(0.1), mesh=one_mesh, key=jax.random.key(0), split=2,
                     layout=Layout(min_shard=1), ahead=ahead)
        tr.phase_passes.read(((_NoopDeviceStep(),),))
        return tr

    from test_grpo import BEHAVIOR_LOG_PROBS_KEY, OLD_LOG_PROBS_KEY, _distilled_batch

    from dew.objectives.rl import GRPOObjective

    def policy(ahead):
        objective = GRPOObjective(_model(), 11, oprd_lambda=0.5, oprd_decay_steps=2)
        return Trainer(objective, optax.sgd(0.1), mesh=one_mesh, key=jax.random.key(0), split=3,
                       layout=Layout(min_shard=1), ahead=ahead)

    # The policy needs a whole-step verdict although its packed rows need no device transform.
    old = np.zeros((3, 12), np.float32)
    batch = {**_distilled_batch(0), OLD_LOG_PROBS_KEY: old, BEHAVIOR_LOG_PROBS_KEY: old}
    _, _, verdict, _ = restart(batch, policy)
    assert verdict.candidate.prepared_live == verdict.candidate.prepared_arg == 0
    tr, st, planned, ahead_split = restart(toks, train)

    # Row 18949: `lowered_for` includes named `prepare` lowering beside `step`, and `_step_programs` prices
    # `prepare` with the full resident state external and `built=0`.
    progs, _ = lowered_for(tr._stepping(), tr.objective, st, toks, "sm100", narrow=True)
    assert [name for name, _ in progs] == ["step", "prepare"]
    from dew.distributed.placement import placed_bytes
    from dew.training.ahead import _step_programs

    assert planned.prepare is not None
    by_exe = {exe: (held, built) for exe, held, built in _step_programs(planned, {}, st)}
    prep_held, prep_built = by_exe[planned.prepare.executable]
    assert prep_built == 0
    assert prep_held == placed_bytes(st, memory="device") + planned.candidate.held, (prep_held, prep_built)
    # The need a kept step states (`ahead.planned_need`, which `kept_steps.packaged` records) admits a GPU
    # whose pool is that need, as the planner admits the plan there (`Planned.fits`): the bytes its prepare
    # runs beside and its step's prefetched batches counted, on a GPU its device stands in for (row 21843).
    from dew._devices import STATED_GPUS, StatedGpu
    from dew.training.ahead import planned_need

    stand_in = next(iter(one_mesh.devices.flat))
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(STATED_GPUS, stand_in, StatedGpu(memory=1 << 40, share=1.0))
        need = planned_need(planned, st, stand_in)
        assert need is not None
        mp.setitem(STATED_GPUS, stand_in, StatedGpu(memory=need, share=1.0))
        assert planned.fits(one_mesh, planned.candidate.held, placed=True).fit, need
    _check_compile_only_prepare_state_residency(_model, one_mesh, toks, st, planned, ahead_split)

    # Row 18951: abstract `_host_run` keeps `window_size` as `ShapeDtypeStruct` (no concrete `device_put`).
    host_tr = Trainer(LMObjective(_model(), 7), optax.sgd(0.1), mesh=one_mesh, key=jax.random.key(0),
                      accumulation=2,
                      layout=Layout(min_shard=1, host=("variables",)))
    abs_st = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), st)
    abs_batch = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), toks)
    _, held_abs, _ = host_tr._compiler._host_run(
        host_tr._stepping(), abs_st, abs_batch, one_mesh, lambda x, _s: x)
    assert isinstance(held_abs.window_size, jax.ShapeDtypeStruct)


def _check_compile_only_prepare_state_residency(make_model, one_mesh, toks, st, planned, ahead_split) -> None:
    """Row 18939: compile-only `FitSearch.fitting` and `Planned.fits` charge persistent `state_resident`
    against batch-only `prepare` without double-charging attached devices that already hold the state."""
    from dew._devices import STATED_GPUS, StatedGpu
    from dew.distributed.placement import placed_bytes
    from dew.telemetry.instrumentation import CompiledMemory
    from dew.training import Layout, Trainer, memory as memory_mod
    from dew.training.planning import PlanRefused

    state_bytes = placed_bytes(st, memory="device")
    assert planned.candidate.state_resident == state_bytes and state_bytes > 0
    kib = 1 << 10
    prep_temp = 2 * state_bytes
    limit = 2 * state_bytes + planned.candidate.held + state_bytes // 2
    # `prepare` alone (`2 * state_bytes + held`) fits `limit` if `state_resident` is omitted, but overflows
    # once `state_resident` is charged; `step` itself fits `limit` easily so only `prepare` decides refusal.
    step_mem = CompiledMemory(argument=state_bytes + 4 * kib, output=4 * kib, alias=4 * kib, temp=4 * kib,
                              generated_code=0)
    prep_mem = CompiledMemory(argument=4 * kib, output=4 * kib, alias=0, temp=prep_temp, generated_code=0)
    prep_need = prep_temp + planned.candidate.held
    assert prep_need + 8 * kib < limit < state_bytes + prep_need

    def synth_mem(exe):
        in_leaves = len(jax.tree.leaves(exe.in_avals))
        return prep_mem if in_leaves <= 2 else step_mem

    one_dev = next(iter(one_mesh.devices.flat))
    # Only preparation can miss. Compare the same step against both pools,
    # without asking for a separate training program for every remat policy.
    co_tr = Trainer(LMObjective(make_model(), 7), optax.sgd(0.1), mesh=one_mesh, key=jax.random.key(0),
                    split=2, remat="none", layout=Layout(min_shard=1))
    co_tr.phase_passes.read(((_NoopDeviceStep(),),))
    abs_st = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=a.sharding), st)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(STATED_GPUS, one_dev, StatedGpu(memory=limit, share=1.0))
        mp.setattr(memory_mod, "compiled_memory", synth_mem)
        with pytest.raises(PlanRefused):
            co_tr._compiled_plan(abs_st, toks, None)
        assert not planned.fits(one_mesh, planned.candidate.held, placed=True).fit

    # On an attached device already holding `state_bytes`, `Planned.fits` must NOT double-charge
    # `state_bytes` for `prepare`, AND must charge ALL `split` prepared outputs (`prepared_live +
    # prepared_arg`) against `step` since no prepared microbatch exists in live memory yet (row 19021).
    prep_arg = planned.candidate.prepared_arg
    assert prep_arg > 0 and planned.candidate.prepared_live == prep_arg
    attached_limit = state_bytes + prep_temp + planned.candidate.held + 16 * kib
    attached_pool = {
        "bytes_limit": attached_limit,
        "bytes_in_use": state_bytes,
        "pool_bytes": attached_limit,
        "largest_free_block_bytes": attached_limit - state_bytes,
    }
    assert attached_limit < 2 * state_bytes + prep_temp + planned.candidate.held
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(memory_mod, "compiled_memory", synth_mem)
        mp.setattr(memory_mod, "device_memory", lambda _dev, _res=0: dict(attached_pool))
        assert planned.fits(one_mesh, planned.candidate.held, placed=True).fit

    # Tight attached pool that holds 1 prepared microbatch (`prepared_live`) but NOT 2 (`prepared_live +
    # prepared_arg`): attached `Planned.fits` must refuse, and adding `prep_arg` room must admit (19021).
    # Keep `tight_step_temp >= 2 * held` so `largest_free_block_bytes >= 2 * beside` under BFC splitting.
    tight_step_temp = 2 * planned.candidate.held
    step_tight_mem = CompiledMemory(argument=state_bytes + prep_arg, output=0, alias=0,
                                    temp=tight_step_temp, generated_code=128)
    prep_small_mem = CompiledMemory(argument=4 * kib, output=2 * prep_arg, alias=0,
                                    temp=4 * kib, generated_code=256)
    base_need = state_bytes + planned.candidate.held + tight_step_temp
    short_limit = base_need + prep_arg + prep_arg // 2
    ok_limit = base_need + 2 * prep_arg + kib

    def synth_tight(exe):
        return prep_small_mem if len(jax.tree.leaves(exe.in_avals)) <= 2 else step_tight_mem

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(memory_mod, "compiled_memory", synth_tight)
        mp.setattr(memory_mod, "device_memory", lambda _dev, _res=0: {
            "bytes_limit": short_limit, "bytes_in_use": state_bytes,
            "pool_bytes": short_limit, "largest_free_block_bytes": short_limit - state_bytes,
        })
        assert not planned.fits(one_mesh, planned.candidate.held, placed=True).fit
        mp.setattr(memory_mod, "device_memory", lambda _dev, _res=0: {
            "bytes_limit": ok_limit, "bytes_in_use": state_bytes,
            "pool_bytes": ok_limit, "largest_free_block_bytes": ok_limit - state_bytes,
        })
        assert planned.fits(one_mesh, planned.candidate.held, placed=True).fit
    _check_prepare_code_pretrace_and_streaming(
        make_model, one_mesh, toks, st, abs_st, planned, ahead_split, synth_tight)


def _check_prepare_code_pretrace_and_streaming(
    make_model, one_mesh, toks, st, abs_st, planned, ahead_split, synth_tight,
) -> None:
    """Rows 19022-19024, 19026: `prepare` code budget, pretrace companion identity, pricing, and
    streamed host-master `split` preparation."""
    from dew.distributed.batches import placed_abstract
    from dew.nn.kernels import generation
    from dew.telemetry.instrumentation import StepFlops
    from dew.training import (
        Layout,
        Trainer,
        compiler as compiler_mod,
        memory as memory_mod,
        streaming as streaming_mod,
    )
    from dew.training._fit import FitRun
    from dew.training.memory import CodeBounded, code_bytes
    from dew.training.repricing import compiled_seconds, gated, scheduled, update_seconds
    from dew.training.startup import Startup

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(memory_mod, "compiled_memory", synth_tight)
        expected_code = code_bytes(*(exe for _, exe in planned.inventory()))
        without_prepare = code_bytes(*(exe for role, exe in planned.inventory() if role != "prepare"))
        assert expected_code == without_prepare + 256
        run = FitRun(0.0, Startup(), compiled=CodeBounded(1024))
        run.hold_step("sig", (lambda *_: None, None), planned.executable, planned, "prog")
        assert run.compiled.bytes == expected_code, (run.compiled.bytes, expected_code)

    adm_tr = Trainer(LMObjective(make_model(), 7), optax.sgd(0.1), mesh=one_mesh, key=jax.random.key(0),
                     split=2, layout=Layout(min_shard=1), ahead=ahead_split)
    adm_tr.phase_passes.read(((_NoopDeviceStep(),),))
    adm_tr._handed_ahead()
    assert adm_tr._compiler.ahead is ahead_split
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(compiler_mod, "agreed_values", _beside(
            lambda vote: {"id": {**vote["id"], "prepare": "prog-prep-other"}, "ready": True}))
        assert adm_tr._compiler.pretrace_admit(adm_tr._stepping(), abs_st, toks, st.variables) is None
        assert adm_tr._compiler.ahead is None

    h100 = generation.gpu_target("NVIDIA H100 80GB HBM3")
    # A loader batch's prepare priced once beside each microbatch's program (`repricing.scheduled`), each as
    # its compiled module states its work.
    prepared = planned.prepare.executable
    step, prep = (compiled_seconds(executable, h100) for executable in (planned.executable, prepared))
    assert step is not None and prep is not None and prep > 0
    assert update_seconds(scheduled(planned.executable, 2, 1, prepared), h100) == 2 * step + prep
    assert update_seconds(scheduled(planned.executable, 2, 1), h100) == 2 * step
    # A commit the host counts (no admission its step states, `repricing.gated`) priced once an update, an
    # eighth of a batch at eight batches an update (row 21392: once a batch), a compiled program its stand-in.
    assert not gated(planned.executable, None)
    assert update_seconds(scheduled(planned.executable, 2, 8, commit=prepared), h100) == 2 * step + prep / 8
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(streaming_mod, "step_flops",
                   lambda exe: StepFlops(10.0, 10.0) if exe is planned.prepare.executable
                   else StepFlops(100.0, 100.0))
        with generation.assumed(h100):
            with_prep = streaming_mod.priced(planned, jnp.bfloat16)
            no_prep = streaming_mod.priced(dataclasses.replace(planned, prepare=None), jnp.bfloat16)
        assert with_prep.compute is not None and no_prep.compute is not None
        assert with_prep.compute > no_prep.compute

    gpu_mesh = MeshSpec().build(list(generation.compile_only_gpus("sm90", 1, 80 * 2**30)))
    stream_tr = Trainer(LMObjective(make_model(), 7), optax.sgd(0.1), mesh=gpu_mesh, key=jax.random.key(0),
                        split=2, layout=Layout(host=streaming_mod.STREAMED))
    stream_start = stream_tr._started("never")
    abs_gpu_batch = placed_abstract(gpu_mesh, {"text": np.zeros((2, 8), np.int32)})
    prep_compiled = 0
    real_compiled_prepare = streaming_mod.HostExecution.compiled_prepare

    def spy_compiled_prepare(self, batch_arg, updates):
        nonlocal prep_compiled
        prep_compiled += 1
        assert self.split == 2
        compiled = real_compiled_prepare(self, batch_arg, updates)
        # A language model's split admits no whole-step device verdict: its transforms stay inside the step,
        # no `host_prepare` program compiled (row 19177).
        assert compiled == (None, None) and not self._pre_transformed
        return compiled

    with generation.assumed(h100), pytest.MonkeyPatch.context() as mp:
        mp.setattr(streaming_mod.HostExecution, "compiled_prepare", spy_compiled_prepare)
        fits_s, _, price_s = streaming_mod.streamed(
            stream_tr, stream_start, abs_gpu_batch, jnp.bfloat16, (_NoopDeviceStep(),), 0.0)
    assert fits_s and prep_compiled == 1 and price_s is not None


def _check_pretrace_links_and_errors(cpu_mesh, batch, fit_ahead, fit_exe) -> None:
    """Rows 18878, 18879: `_plan` agrees on `self.ahead` before calling `self.links(mesh)`, never
    caches rejected artifact links in `_ahead_links`/`_bandwidths`, and wraps local key validation errors
    inside `agreed_values`."""
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.sharding import Link
    from dew.training import ahead as ahead_mod, compiler as compiler_mod

    tp_mesh = MeshSpec(tensor=2).build(compile_only_gpus("sm90", 2))
    artifact_link = Link(1.23e11, 1.0e15)
    linked_ahead = dataclasses.replace(fit_ahead, links={"tensor": artifact_link})
    tp_trainer = fine_tune(cpu_mesh, dtype="float32", ahead=linked_ahead)
    tp_trainer.place()
    assert tp_trainer._compiler.links(tp_mesh)["tensor"].bytes_per_second == artifact_link.bytes_per_second
    assert (tp_mesh, "tensor") not in tp_trainer._compiler._bandwidths
    tp_trainer._compiler.ahead = None
    assert tp_trainer._compiler._ahead_links == {}
    assert tp_trainer._compiler.links(tp_mesh)["tensor"].bytes_per_second != artifact_link.bytes_per_second

    order_trainer = fine_tune(cpu_mesh, dtype="float32", ahead=linked_ahead)
    order_state, _, _ = order_trainer.place()
    events: list[tuple[str, bool]] = []
    real_links = compiler_mod.StepCompiler.links

    def spy_links(self, mesh_arg):
        events.append(("links", self.ahead is None))
        return real_links(self, mesh_arg)

    def peer_missing_ahead(vote):
        del vote
        events.append(("vote", order_trainer._compiler.ahead is None))
        return {"id": None, "ready": False}

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(compiler_mod.StepCompiler, "links", spy_links)
        mp.setattr(compiler_mod, "agreed_values", _beside(peer_missing_ahead))
        order_trainer.compile(order_state, batch)
    assert events and events[0][0] == "vote", events
    links_events = [cleared for kind, cleared in events if kind == "links"]
    assert links_events and all(links_events), events
    assert order_trainer._compiler.ahead is None and order_trainer._compiler._ahead_links == {}

    err_trainer = fine_tune(cpu_mesh, dtype="float32", ahead=fit_ahead)
    err_state, _, _ = err_trainer.place()
    agreed_phases: list[str] = []
    real_agreed_values = compiler_mod.agreed_values

    def spy_agreed_values(phase, operation, said):
        agreed_phases.append(phase)
        return real_agreed_values(phase, operation, said)

    def failing_autotune(_devices):
        raise FileNotFoundError("transient autotune cache entry vanished")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(compiler_mod, "agreed_values", spy_agreed_values)
        mp.setattr(ahead_mod, "autotune_digest", failing_autotune)
        with pytest.raises(FileNotFoundError):
            err_trainer._compiler.pretrace_admit(
                err_trainer._stepping(), err_state, batch, err_state.variables)
    assert agreed_phases[-1] == "pre-trace key", agreed_phases
    _check_pretrace_resource_refusal_and_restore(cpu_mesh, batch, fit_ahead, fit_exe, artifact_link)


def _check_pretrace_resource_refusal_and_restore(
    cpu_mesh, batch, fit_ahead, fit_exe, artifact_link,
) -> None:
    """Rows 18878, 18907: `CommunicatorRoom` on pre-trace load retires `self.ahead` and its links before
    live planning so `FitSearch` never retries the rejected binary and `Compiled.links` reports live links;
    a pending restore callback lands before real `step_fits` allocator admission without double-counting."""
    from dew import communicators
    from dew.nn.kernels.generation import gpu_target
    from dew.telemetry.instrumentation import CompiledMemory
    from dew.training import memory as memory_mod
    from dew.training.ahead import AheadOfTime, BuildTarget, Executable, pretrace_key_for

    live_link = Link(4.56e11, 2.0e15)
    tp_cpu_mesh = MeshSpec(tensor=2).build(jax.devices("cpu")[:2])
    tp_base = fine_tune(tp_cpu_mesh, dtype="float32", links={"tensor": artifact_link})
    with tp_base._compiler.recording_pretrace():
        tp_base.fit(batch, steps=1, log_every=1)
    assert tp_base.executable is not None and tp_base._compiler._last_pretrace is not None
    assert tp_base._shape.decided is not None
    tp_info = tp_base._compiler._last_pretrace
    tp_devices = list(tp_cpu_mesh.devices.flat)
    tp_target = gpu_target()
    tp_key = pretrace_key_for(
        tp_info.digest, target=tp_target, devices=tp_devices, mesh_shape=tp_cpu_mesh.shape,
        links={"tensor": artifact_link}, gathered=tp_info.gathered, inspection=tp_info.inspection,
        sampled_passes=tp_info.sampled_passes, staging_sites=tp_info.staging_sites,
        split=tp_base._shape.decided, rung=tp_info.rung, examples=tp_info.examples)
    assert tp_key is not None
    tp_ahead = AheadOfTime(
        tp_target.generation, len(tp_devices), dict(tp_cpu_mesh.shape), "synthetic-tp",
        Executable.of(tp_base.executable, target=tp_devices), flops=tp_base.step_flops,
        argument_bytes=0, output_bytes=0,
        alias_bytes=0, temp_bytes=0, code_bytes=0, links={"tensor": artifact_link},
        target=tp_target, plan=tp_base.plan,
        built=BuildTarget.of(tp_devices), pretrace_key=tp_key, copies=())

    def recorded(trainer) -> list:
        """The link figures the run's checkpoint records, which a resume traces with."""
        return [*trainer._compiler.checkpoint_rung().get("links", {}).values()]

    # Taken, the artifact's link is the run's: its resume compiles the program the run stepped (row 20804).
    taking = fine_tune(tp_cpu_mesh, dtype="float32", ahead=tp_ahead, links={"tensor": live_link})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Executable, "loaded", lambda self, devices: tp_base.executable)
        mp.setattr(AheadOfTime, "derived_for", lambda self, _d: self.target)
        taking.fit(batch, steps=1, log_every=1)
    assert taking.executable is tp_base.executable
    assert recorded(taking) == [artifact_link.bytes_per_second]

    comm_trainer = fine_tune(tp_cpu_mesh, dtype="float32", ahead=tp_ahead, links={"tensor": live_link})
    load_attempts, taken_attempts = 0, 0

    def raise_comm_room(self, devices):
        nonlocal load_attempts
        load_attempts += 1
        raise communicators.CommunicatorRoom(
            "insufficient communicator headroom", {0: 64 << 20}, {0: 16 << 20})

    def count_taken(self, lowered, options, *, devices=None):
        nonlocal taken_attempts
        taken_attempts += 1
        return tp_base.executable

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Executable, "loaded", raise_comm_room)
        mp.setattr(AheadOfTime, "taken", count_taken)
        comm_trainer.fit(batch, steps=1, log_every=1)
    assert load_attempts == 1 and taken_attempts == 0, (load_attempts, taken_attempts)
    assert comm_trainer._compiler.ahead is None and comm_trainer._compiled is not None
    assert comm_trainer._compiled.links["tensor"].bytes_per_second == live_link.bytes_per_second
    assert recorded(comm_trainer) == [live_link.bytes_per_second]

    from types import SimpleNamespace

    fit_state, _, _ = fine_tune(cpu_mesh, dtype="float32").place()
    mib = 1 << 20
    step_mem = CompiledMemory(argument=70 * mib, output=10 * mib, alias=10 * mib, temp=40 * mib,
                              generated_code=0)
    real_started = Trainer._started
    real_admit = Trainer._admit_fit
    for limit_mib, expect_admit in ((100, False), (150, True)):
        mem_state = {
            "bytes_limit": limit_mib * mib,
            "bytes_in_use": 10 * mib,
            "pool_bytes": limit_mib * mib,
            "largest_free_block_bytes": (limit_mib - 10) * mib,
        }
        restore_calls = 0
        admit_seen: list[tuple[bool, bool]] = []

        def land_restore(state=mem_state):
            nonlocal restore_calls
            if restore_calls == 0:
                state["bytes_in_use"] += 70 * mib
                state["largest_free_block_bytes"] -= 70 * mib
            restore_calls += 1
            return (fit_state, None)

        def started_with_restore(self, *args, _land=land_restore, **kwargs):
            return dataclasses.replace(real_started(self, *args, **kwargs),
                                       restoring=SimpleNamespace(result=_land))

        def spy_admit(self, *args, _seen=admit_seen, **kwargs):
            real_admit(self, *args, **kwargs)
            _seen.append((self._compiler.unplaced is not None, self._compiler.ahead is fit_ahead))

        res_trainer = fine_tune(cpu_mesh, dtype="float32", ahead=fit_ahead)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(Trainer, "_started", started_with_restore)
            mp.setattr(Trainer, "_admit_fit", spy_admit)
            mp.setattr(Executable, "loaded", lambda self, devices: fit_exe)
            mp.setattr(memory_mod, "device_memory", lambda _dev, _res=0, s=mem_state: dict(s))
            mp.setattr(memory_mod, "compiled_memory",
                       lambda exe: step_mem if exe is fit_exe else None)
            res_trainer.fit(batch, steps=1, log_every=1)
        assert restore_calls >= 1 and admit_seen == [(expect_admit, expect_admit)], (
            limit_mib, restore_calls, admit_seen)


def _check_pretrace_public_fit_zero_traces(cpu_mesh, batch, fit_ahead, fit_exe) -> None:
    """Rows 18791, 18995, 19002: public `Trainer.fit` reuses the pre-trace executable inside `agreed`
    after `placed=False` and `placed=True` admission without invoking live candidate tracing."""
    from dew.training import compiler as compiler_mod
    from dew.training.ahead import Executable
    from dew.training.planning import Planned

    real_fits = Planned.fits
    fit_reloaded = fine_tune(cpu_mesh, dtype="float32", ahead=fit_ahead)
    loaded_in_agreed, fit_calls = [], []
    in_agreed = False
    real_agreed = compiler_mod.agreed_values

    def forbid_cand(*args, **kwargs):
        raise AssertionError("public Trainer.fit must not trace candidate_for on pretrace hit")

    def spy_agreed(what, action, *args, **kwargs):
        nonlocal in_agreed
        prev, in_agreed = in_agreed, True
        try:
            return real_agreed(what, action, *args, **kwargs)
        finally:
            in_agreed = prev

    def spy_fits(self, mesh_arg, held_b, built_b=0, *, sampled=True, placed=True):
        fit_calls.append((held_b, built_b, placed))
        return real_fits(self, mesh_arg, held_b, built_b, sampled=sampled, placed=placed)

    def spy_load(self, devices):
        loaded_in_agreed.append(in_agreed)
        return fit_exe

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(compiler_mod, "candidate_for", forbid_cand)
        mp.setattr(compiler_mod, "agreed_values", spy_agreed)
        mp.setattr(Planned, "fits", spy_fits)
        mp.setattr(Executable, "loaded", spy_load)
        done = fit_reloaded.fit(batch, steps=1, log_every=1)
    assert int(done.step) == 1 and fit_reloaded.executable is fit_exe
    (admitted,) = fit_reloaded.plan["probes"]
    assert admitted["ahead"] and "compiled" not in admitted["spent"]
    assert admitted["headroom"] == fit_reloaded.plan["placed"]["headroom"]
    assert loaded_in_agreed == [True], loaded_in_agreed
    assert any(not placed and held_b > 0 for held_b, _, placed in fit_calls), fit_calls
    assert any(placed for _, _, placed in fit_calls), fit_calls


def _check_aot_b1_handed_autotune_and_resume(cpu_mesh, batch, fit_ahead, tmp_path) -> None:
    """Rows 18989, 18990, 18993, 19029: verify (1) step-bounded AdamW `ParamGroup.b1` horizons flow via
    state operands so an executable reused at a different `steps=` applies the new `b1` schedule (even with
    constant `lr`); (2) `_handed_ahead` agrees on target admission/refusal across ranks; (3) per-fusion
    autotune cache dir digest is content-addressed; (4) `TrainerConfig.resumes()` and `compile_ahead`
    preserve `resume='never' | 'require'`."""
    from dew.checkpoints import Checkpoints
    from dew.optim import AdamW, Cosine, OptimConfig, ParamGroup
    from dew.optim_schedules import injected_edited
    from dew.training import ahead as ahead_mod
    from dew.training.ahead import AheadOfTime, BuildTarget, Executable, pretrace_key_for

    def read_b1(opt_state) -> float:
        found: list[float] = []

        def visit(_path, node):
            if "b1" in node.hyperparams:
                found.append(float(node.hyperparams["b1"]))
            return node

        injected_edited(opt_state, visit)
        assert len(found) == 1, found
        return found[0]

    # Row 18989: constant lr + step-bounded b1 schedule reuses the compiled step across `steps=2` -> `steps=4`
    # in public `Trainer.fit` while applying the new `steps=4` b1 horizon (not the closed-over `steps=2` one).
    b1_optim = OptimConfig(
        optimizer=AdamW(), lr=1e-2,
        param_groups=(ParamGroup("all", ("*",), b1=Cosine(peak_value=0.95, end_value=0.1, warmup_steps=0)),),
    )

    def make_b1_trainer(ahead=None, checkpoints=None):
        model = models.build("causal_transformer", vocab_size=VOCAB, **{**TINY_DECODER, "dtype": "float32"},
                             num_kv_heads=2)
        return Trainer(LMObjective(model, 7), b1_optim, mesh=cpu_mesh, key=jax.random.key(0),
                       checkpoints=checkpoints,
                       layout=Layout(min_shard=1), ahead=ahead)

    short_tr = make_b1_trainer()
    with short_tr._compiler.recording_pretrace():
        short_tr.fit(batch, steps=2, log_every=2)
    assert short_tr.executable is not None and short_tr._compiler._last_pretrace is not None
    assert short_tr._shape.decided is not None
    short_info = short_tr._compiler._last_pretrace
    cpu_devices = list(cpu_mesh.devices.flat)
    cpu_target = ahead_mod.gpu_target()
    b1_links = short_tr._compiler.links(cpu_mesh)
    b1_key = pretrace_key_for(
        short_info.digest, target=cpu_target, devices=cpu_devices, mesh_shape=cpu_mesh.shape,
        links=b1_links, gathered=short_info.gathered, inspection=short_info.inspection,
        sampled_passes=short_info.sampled_passes, staging_sites=short_info.staging_sites,
        split=short_tr._shape.decided, rung=short_info.rung, examples=short_info.examples)
    assert b1_key is not None
    b1_ahead = AheadOfTime(
        cpu_target.generation, len(cpu_devices), dict(cpu_mesh.shape), "b1-synthetic",
        Executable.of(short_tr.executable, target=cpu_devices), flops=short_tr.step_flops,
        argument_bytes=0, output_bytes=0,
        alias_bytes=0, temp_bytes=0, code_bytes=0, links=dict(b1_links),
        target=cpu_target, plan=short_tr.plan, built=BuildTarget.of(cpu_devices),
        pretrace_key=b1_key, copies=())

    fresh_done = make_b1_trainer().fit(batch, steps=4, log_every=4)
    reused_tr = make_b1_trainer(ahead=b1_ahead)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Executable, "loaded", lambda self, devices: short_tr.executable)
        mp.setattr(AheadOfTime, "derived_for", lambda self, _d: self.target)
        reused_done = reused_tr.fit(batch, steps=4, log_every=4)
    from reference_error import assert_rows_near

    assert reused_tr.executable is short_tr.executable
    for fresh_leaf, reused_leaf in zip(
        jax.tree.leaves(fresh_done.variables), jax.tree.leaves(reused_done.variables), strict=True,
    ):
        a = np.asarray(reused_leaf, np.float64)
        b = np.asarray(fresh_leaf, np.float64)
        assert_rows_near(a.reshape(-1, a.shape[-1] if a.ndim else 1),
                         b.reshape(-1, b.shape[-1] if b.ndim else 1),
                         "b1 horizon reuse", scaled=1e-6)
    # Also confirm that at step 2 of a 20-step horizon, `b1` stays near 0.94 rather than decaying to 0.1.
    from dew.training.budget import Pause

    long_tr = make_b1_trainer(ahead=b1_ahead, checkpoints=Checkpoints(str(tmp_path / "b1_pause")))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Executable, "loaded", lambda self, devices: short_tr.executable)
        mp.setattr(AheadOfTime, "derived_for", lambda self, _d: self.target)
        long_state = long_tr.fit(batch, steps=20, log_every=2, stop=Pause(0.1))
    assert long_tr.executable is short_tr.executable
    assert int(long_state.step) == 2 and read_b1(long_state.opt_state) > 0.9, read_b1(long_state.opt_state)
    _check_bt11_migration_and_context_contracts(
        make_b1_trainer, fresh_done, b1_ahead, b1_key, cpu_devices, batch, tmp_path)
    _check_aot_handed_autotune_and_resume(cpu_mesh, batch, fit_ahead, tmp_path)


def _check_bt11_migration_and_context_contracts(
    make_b1_trainer, fresh_done, b1_ahead, b1_key, cpu_devices, batch, tmp_path,
) -> None:
    """Verify (1) pre-change Optax `WrappedScheduleState(count)` b1 checkpoints migrate cleanly into
    `RateState` preserving Adam moments and resumed `b1` schedule; (2) `executable_only()` is untraced and
    resets its ContextVar token without poisoning `trace_context`/`price_context`; (3) legacy v1 GPU
    `pretrace_key` entries carrying `"tpu_compiler": None` remain admissible."""
    from reference_error import assert_rows_near

    from dew.checkpoints import Checkpoints
    from dew.data.dataset import DataPartition
    from dew.nn.kernels import options as kernel_options
    from dew.optim_schedules import RateState, injected_edited, wrapped_schedule_state_type
    from dew.telemetry.compiles import executable_only
    from dew.training.budget import Pause

    # 1. Pre-change `WrappedScheduleState(count)` checkpoint migration through public `Trainer.fit`.

    base_dir = tmp_path / "b1_base_wrapped"
    legacy_dir = tmp_path / "b1_legacy_wrapped"
    base_state = make_b1_trainer(checkpoints=Checkpoints(str(base_dir))).fit(
        batch, steps=4, checkpoint_every=2, log_every=2, stop=Pause(0.5))
    assert int(base_state.step) == 2, base_state.step
    saved_pos = Checkpoints(str(base_dir)).position(2, DataPartition())

    def to_legacy_b1(_path, node):
        if isinstance(node.hyperparams_states.get("b1"), RateState):
            wrapped = wrapped_schedule_state_type()(count=node.hyperparams_states["b1"].updates)
            return node._replace(hyperparams_states={**node.hyperparams_states, "b1": wrapped})
        return node

    legacy_state = dataclasses.replace(
        base_state, opt_state=injected_edited(base_state.opt_state, to_legacy_b1))
    with Checkpoints(str(legacy_dir)) as writer:
        writer.save(2, legacy_state, saved=saved_pos, share=DataPartition())
        writer.wait()
    # Direct abstract restore without concrete schedule rates/horizons must refuse instead of zeroing.
    abstract_tpl = jax.tree.map(
        lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=a.sharding)
        if isinstance(a, jax.Array) else a,
        base_state,
    )
    with pytest.raises(ValueError):
        Checkpoints(str(legacy_dir)).restore(abstract_tpl, 2)
    # Direct concrete restore preserves real rates/horizons and saved step count.
    concrete_restored, _ = Checkpoints(str(legacy_dir)).restore(base_state, 2)
    for orig_leaf, got_leaf in zip(
        jax.tree.leaves(base_state.opt_state), jax.tree.leaves(concrete_restored.opt_state), strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(got_leaf), np.asarray(orig_leaf))

    # A schedule's state an earlier Dew held fewer step horizons of (a derived one it held none of, as
    # `OneCycle.horizons`' fall) restores with the run's own for the rest (row 19286).
    def to_short_horizons(_path, node):
        held = node.hyperparams_states.get("b1")
        if isinstance(held, RateState):
            short = held._replace(horizons={name: value for name, value in held.horizons.items()
                                            if name != "warmup"})
            return node._replace(hyperparams_states={**node.hyperparams_states, "b1": short})
        return node

    short_dir = tmp_path / "b1_short_horizons"
    with Checkpoints(str(short_dir)) as writer:
        writer.save(2, dataclasses.replace(
            base_state, opt_state=injected_edited(base_state.opt_state, to_short_horizons)),
            saved=saved_pos, share=DataPartition())
        writer.wait()
    short_restored, _ = Checkpoints(str(short_dir)).restore(base_state, 2)
    for orig_leaf, got_leaf in zip(
        jax.tree.leaves(base_state.opt_state), jax.tree.leaves(short_restored.opt_state), strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(got_leaf), np.asarray(orig_leaf))
    resumed_done = make_b1_trainer(checkpoints=Checkpoints(str(legacy_dir))).fit(batch, steps=4, log_every=4)
    for fresh_leaf, resumed_leaf in zip(
        jax.tree.leaves(fresh_done.variables), jax.tree.leaves(resumed_done.variables), strict=True,
    ):
        a = np.asarray(resumed_leaf, np.float64)
        b = np.asarray(fresh_leaf, np.float64)
        assert_rows_near(a.reshape(-1, a.shape[-1] if a.ndim else 1),
                         b.reshape(-1, b.shape[-1] if b.ndim else 1),
                         "wrapped b1 checkpoint migration", scaled=1e-6)

    # 2. `executable_only()` never leaks into `trace_context()` or invalidates `price_context()`, and
    # resolving `wrapped_schedule_state_type()` inside `executable_only()` creates no JAX array/trace.
    tc_before = kernel_options.trace_context()
    pc_before = kernel_options.price_context()
    assert pc_before is not None
    wrapped_schedule_state_type.cache_clear()
    with executable_only():
        assert wrapped_schedule_state_type().__name__ == "WrappedScheduleState"
        assert kernel_options.trace_context() == tc_before
        assert kernel_options.price_context() == pc_before
    assert kernel_options.trace_context() == tc_before
    assert kernel_options.price_context() == pc_before

    # 3. Legacy v1 GPU pretrace keys with redundant `"tpu_compiler": None` stay admissible.
    from dew.training.ahead import AheadOfTime

    legacy = dataclasses.replace(b1_ahead, pretrace_key={**b1_key, "tpu_compiler": None})
    object.__setattr__(legacy, "own", True)
    archive = tmp_path / "earlier.dew-aot"
    legacy.save(archive)
    legacy_ahead = AheadOfTime.load(archive)
    assert legacy_ahead.pretrace_admits(b1_key, devices=cpu_devices, has_sampled=False)
    wrong_dev = dataclasses.replace(legacy_ahead, built=dataclasses.replace(legacy_ahead.built, devices=999))
    assert not wrong_dev.pretrace_admits(b1_key, devices=cpu_devices, has_sampled=False)


def _check_aot_handed_autotune_and_resume(cpu_mesh, batch, fit_ahead, tmp_path) -> None:
    """Rows 18990, 18993, 19029: verify `_handed_ahead` rank agreement, content-addressed autotune digest,
    and `TrainerConfig.resumes()` / `compile_ahead(..., resume=...)`."""
    from dew.checkpoints import Checkpoints
    from dew.config.trainer import TrainerConfig
    from dew.training import trainer as trainer_mod
    from dew.training.ahead import autotune_digest, compile_ahead

    # Row 18990: `_handed_ahead` routes `runnable` through `agreed_values` so a partial untuned verdict
    # clears `ahead` on every rank and a local target refusal raises through the agreement phase.
    handed_phases: list[str] = []

    def peer_untuned(phase, operation, said):
        handed_phases.append(phase)
        local = operation()
        return local, [said(local), False]

    agree_tr = fine_tune(cpu_mesh, dtype="float32", ahead=fit_ahead)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trainer_mod._coordination, "agreed_values", peer_untuned)
        agree_tr._handed_ahead()
    assert handed_phases == ["ahead-of-time target admission"]
    assert agree_tr._compiler.ahead is None and agree_tr._ahead_handed is None

    bad_ahead = dataclasses.replace(fit_ahead, built=dataclasses.replace(fit_ahead.built, devices=999))
    refuse_tr = fine_tune(cpu_mesh, dtype="float32", ahead=bad_ahead)
    refuse_phases: list[str] = []
    real_tr_agreed = trainer_mod._coordination.agreed_values

    def trace_tr_agreed(phase, operation, said):
        refuse_phases.append(phase)
        return real_tr_agreed(phase, operation, said)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trainer_mod._coordination, "agreed_values", trace_tr_agreed)
        with pytest.raises(ValueError):
            refuse_tr._handed_ahead()
    assert refuse_phases == ["ahead-of-time target admission"] and refuse_tr._ahead_handed is bad_ahead

    # A cache supplies a compile only. An explicit load is an input of the run.
    from dew.nn.kernels import compiling

    picks = tmp_path / "autotune"
    picks.mkdir()
    superseded, results = tmp_path / "first.pb", tmp_path / "chosen results.pb"
    tuned_gpus = gpus("sm80")
    with compiling.for_devices(), pytest.MonkeyPatch.context() as mp:
        mp.setenv("XLA_FLAGS", f"--xla_gpu_per_fusion_autotune_cache_dir={picks} "
                               f"--xla_gpu_load_autotune_results={superseded} "
                               rf'--xla_gpu_load_autotune_results="{tmp_path}/chosen\ results.pb"')
        superseded.write_bytes(b"old")
        results.write_bytes(b"pick-aaaa")
        before = autotune_digest(tuned_gpus)
        superseded.unlink()
        (picks / "other.pb").write_bytes(b"another program")
        assert autotune_digest(tuned_gpus) == before
        results.write_bytes(b"pick-bbbb")
        assert autotune_digest(tuned_gpus) != before

    # Row 19029: `TrainerConfig.resumes()` respects `resume='never'` / `resume='require'`, and
    # `compile_ahead(..., resume=...)` honors `resume`.
    ckpt_root = tmp_path / "resume_aot"
    ckpt = Checkpoints(str(ckpt_root / "run1"))
    ckpt_tr = Trainer(
        LMObjective(models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2), 7),
        optax.sgd(0.1), mesh=cpu_mesh, checkpoints=ckpt, key=jax.random.key(0),
        layout=Layout(min_shard=1),
    )
    ckpt_tr.fit(batch, steps=1, checkpoint_every=1, log_every=1)
    assert TrainerConfig(name="run1", checkpoint_dir=str(ckpt_root), resume="never").resumes() is False
    assert TrainerConfig(name="run1", checkpoint_dir=str(ckpt_root), resume="auto").resumes() is True
    assert TrainerConfig(name=None, checkpoint_dir=str(ckpt_root), resume="require").resumes() is True
    assert TrainerConfig(name=None, checkpoint_dir=str(ckpt_root), resume="require").source_placement(
        frozen=False) == {"weights": False}
    empty_ckpt = Checkpoints(str(tmp_path / "empty_aot"))
    empty_gpu_mesh = MeshSpec().build(list(gpus("sm90", count=1, limit=80 * 2**30)))
    empty_tr = Trainer(
        LMObjective(models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2), 7),
        optax.sgd(0.1), mesh=empty_gpu_mesh, checkpoints=empty_ckpt, key=jax.random.key(0),
        layout=Layout(min_shard=1),
    )
    with pytest.raises(ValueError):
        compile_ahead(empty_tr, batch, resume="require")
    ckpt.close()
    empty_ckpt.close()


@pytest.mark.parametrize("platform, code, told", [
    ("tpu", "RESOURCE_EXHAUSTED", True), ("rime_cuda", "RESOURCE_EXHAUSTED", True),
    ("tpu", "INVALID_ARGUMENT", False), ("gpu", "RESOURCE_EXHAUSTED", False)])
def test_a_kept_program_its_devices_have_no_memory_for_is_refused_as_one_compiled_is(
        monkeypatch, platform, code, told):
    """A program an earlier process kept, loaded onto devices whose runtime refuses it, no cause stated: on a
    TPU, or a GPU Rime's plugin runs, for the device's memory, which a server and a scoring warm-up take as
    the room it has (`compiling.OutOfDeviceMemory`), as of a program compiled there. Another failure of
    theirs, or a GPU's of XLA's, which states a refusal for memory as one, is raised as it is."""
    from types import SimpleNamespace

    from jax.experimental import serialize_executable

    from dew.nn.kernels.compiling import OutOfDeviceMemory
    from dew.training.ahead import Executable

    kept = Executable.of(jax.jit(jnp.sin).lower(1.0).compile())

    class Refused(jax.errors.JaxRuntimeError):
        """The runtime's refusal, as it states it."""

        error_code_string = code
        payloads = property(lambda self: {})

    def refusing(*args, **options):
        raise Refused("no memory for its workspace")

    monkeypatch.setattr(serialize_executable, "deserialize_and_load", refusing)
    with pytest.raises(OutOfDeviceMemory if told else Refused) as refused:
        kept.loaded([SimpleNamespace(platform=platform, client=None)])
    assert refused.value.error_code_string == code


def test_compiling_ahead_with_its_frontier_lists_each_rung_above_its_plan_at_fewer_microbatches(
        tmp_path, monkeypatch):
    """Size the step on roomy devices, admit it on tight ones and replay the recorded plan.
    A frontier lists only configurations that improve the microbatch count, besides offloaded siblings."""
    from dew._devices import pool_share
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, remat_record
    from dew.training.ahead import compile_ahead
    from dew.training.memory import recompute_more, recompute_record

    roomy = 2**36
    rows = token_rows(LADDER_VOCAB, BATCH, SEQ_LEN + 1)

    def build(limit, split="auto"):
        return fine_tune(MeshSpec().build(gpus("sm90", limit=limit)), split=split, vocab=LADDER_VOCAB)

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "needs"))
    higher = build(roomy, 1)
    assert recompute_more(higher.objective)
    whole, halves, above = (need_ahead(trainer, rows) for trainer in
                            (build(roomy, 1), build(roomy, 2), higher))
    limit = max(halves, above)
    assert whole > limit, (whole, halves, above)
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "rungs"))
    cold = build(limit)
    earlier = compile_ahead(cold, rows)
    admitted_plan = record(earlier.plan, "plan")
    assert admitted_plan["split"] > 1
    at_its_plan(admitted_plan, listed(admitted_plan["probes"], "probes", read=record, what="probes"))
    assert cold.plan == earlier.plan and recompute_record(cold.objective) == admitted_plan["remat"]
    pool = record(admitted_plan["pool"], "pool")
    assert pool["source"] == "compile_only" and pool["share"] == pool_share() and pool["limit"] == limit
    assert not earlier.tuned and admitted_plan["autotuned"] is False

    trainer = build(limit)
    ahead = compile_ahead(trainer, rows, frontier=True)
    plan = record(ahead.plan, "plan")
    probes = listed(plan["probes"], "probes", read=record, what="probes")
    offloaded = remat_record(REMAT_POLICIES["minimal_offloaded"])
    frontier = [entry for entry in listed(plan["frontier"], "frontier", read=record, what="frontier")
                if entry["remat"] != offloaded]
    rung = ("split", "remat", "head_tile", "head_fused", "xla_defaults", "narrow")
    assert {name: plan[name] for name in rung} == {name: admitted_plan[name] for name in rung}
    assert len(probes) == 1
    splits = [plan["split"], *(entry["split"] for entry in frontier)]
    assert frontier and all(entry["fits"] is True for entry in frontier)
    assert all(isinstance(more, int) and isinstance(fewer, int) and fewer < more
               for more, fewer in itertools.pairwise(splits))
    rungs = [json.dumps({name: entry[name] for name in ("remat", "head_tile", "head_fused")}, sort_keys=True)
             for entry in (plan, *frontier)]
    assert len(set(rungs)) == len(rungs)
    assert trainer.plan == ahead.plan and recompute_record(trainer.objective) == plan["remat"]


@pytest.mark.parametrize("several", [False, True], ids=["one microbatch", "several"])
def test_a_frontier_at_the_ladders_top_lists_its_offloaded_sibling_at_its_last_fit(tmp_path, monkeypatch,
                                                                                    several, scanned_stacks):
    """Offload at the last full-remat fit and restore the selected tile and policy."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, remat_record
    from dew.objectives.base import head_fused_of, head_tile_of
    from dew.training.ahead import compile_ahead
    from dew.training.memory import recompute_record

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "rungs"))
    rows = token_rows(TILED_VOCAB, TILED_BATCH, SEQ_LEN + 1)

    def build(limit, split="auto", remat="full"):
        trainer = fine_tune(MeshSpec().build(gpus("sm90", limit=limit)), split=split, remat=remat,
                            vocab=TILED_VOCAB)
        if several:
            trainer.objective.tile_head()
        return trainer

    capacity = 2**30
    if several:
        one, two, sibling = (need_ahead(build(2**36, split, policy), rows) for split, policy in
                             ((1, "full"), (2, "full"), (2, "minimal_offloaded")))
        capacity = max(two, sibling)
        assert capacity < one, (one, two, sibling)
    trainer = build(capacity)
    ahead = compile_ahead(trainer, rows, frontier=True)
    plan = record(ahead.plan, "plan")
    frontier = listed(plan["frontier"], "frontier", read=record, what="frontier")
    full, offloaded = (remat_record(REMAT_POLICIES[name]) for name in ("full", "minimal_offloaded"))
    if several:
        whole = [probe for probe in plan["probes"]
                 if probe["split"] == 1 and probe["remat"] == full and probe["head_tile"] is not None]
        assert whole and not any(probe["fits"] for probe in whole), plan["probes"]
        assert plan["head_tile"] is not None, plan
    *rungs, sibling = frontier
    last = [entry for entry in (plan, *rungs) if entry["remat"] == full][-1]
    assert plan["remat"] == full
    assert sibling["remat"] == offloaded and sibling["fits"] is True
    assert (sibling["split"], sibling["head_tile"], sibling["head_fused"]) == (
        last["split"], last["head_tile"], last["head_fused"])
    assert recompute_record(trainer.objective) == plan["remat"]
    tile = head_tile_of(trainer.objective)
    assert ([*tile] if tile else None, head_fused_of(trainer.objective)) == (plan["head_tile"],
                                                                             plan["head_fused"])


def test_an_ahead_plan_that_fits_no_device_reports_every_refused_program(tmp_path, monkeypatch):
    """An absent GPU with less memory than even the arguments gets no executable to run. Its
    refusal keeps every candidate's compile evidence, so the offline gate can check refusals too. The
    step starts at its ladder's last remat rung and its split is pinned, so the refusal comes after the
    few rungs left rather than after every policy's compile."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.training.ahead import compile_ahead
    from dew.training.planning import PlanRefused

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    # GPUs that hold the state and the batch between steps, and not a step's temporaries beside them.
    rows = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    held = max(fine_tune(MeshSpec().build(gpus("sm90")), remat=REMAT_POLICIES["full"]).validate(
        rows).device_bytes.values())
    trainer = fine_tune(MeshSpec().build(gpus("sm90", limit=held)), remat=REMAT_POLICIES["full"])
    with pytest.raises(PlanRefused) as refused:
        compile_ahead(trainer, rows)
    probes = refused.value.probes
    assert probes and all(not probe.fits for probe in probes)
    assert all(probe.compile_seconds > 0 for probe in probes)
    assert any(probe.headroom is not None and probe.headroom < 0 for probe in probes)
    # The allocator its closest's headroom read, stated beside it: the GPU's limit.
    (allocator,) = refused.value.allocators
    assert allocator["bytes_limit"] == held
    # What each probe placed beside its temporaries, which its headroom read.
    assert all(probe.beside is not None and probe.beside >= 0 for probe in probes)


GATED_DELTA_AHEAD = """
import dataclasses, functools, json, sys
from pathlib import Path
from run_kinds import lm
from dew.config.lm import LMRunConfig
from dew.nn.kernels.generation import routes
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.registry import ModelConfig
from dew.training.ahead import AheadOfTime, CompiledAhead
from dew.training.targets import AheadTarget
from dew.training.trainer import Trainer

validated = []
check = Trainer._validated
Trainer._validated = lambda self, state: validated.append(None) or check(self, state)
root = Path(sys.argv[1])
model = ModelConfig(functools.partial(CausalTransformer, emb_features=128, num_layers=1, num_heads=2,
    head_dim=64, mlp_features=256, dtype="bfloat16", layer_types=["linear_attention"], kinds={
    "linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {"linear_num_key_heads": 2,
    "linear_num_value_heads": 2, "linear_key_head_dim": 64, "linear_value_head_dim": 64}}}}))
run = LMRunConfig.cli(["--trainer.name", "ahead", "--trainer.checkpoint-dir", str(root / "runs"),
                       "--trainer.steps", "2"],
                      default=dataclasses.replace(lm(root, drawn=False), model=model))
with routes() as taken:
    try:
        run.lower(AheadTarget(generation="sm80", devices=1, path=str(root / "step"), capacity_gib=32.0))
    except CompiledAhead as ended:
        assert ended.code == 0
saved = AheadOfTime.load(root / "step")
print(json.dumps({"generation": saved.generation, "kernels": sorted({(route.choice, route.kernel)
                                                                      for route in taken}),
                  "validated": len(validated)}))
"""
"""A bf16 gated-delta decoder's run compiled ahead for a compile-only A100 by its command's options, as a user
asks it, in a process of its own (`process_support.fresh`): its directory is its argument; it prints the
saved step's generation and every kernel its routes took."""


def test_a_gated_delta_steps_rime_kernels_compile_ahead_for_the_gpu_it_targets(tmp_path):
    """A bf16 gated-delta decoder's run compiled ahead for a compile-only A100 by its command
    (`AheadTarget(generation="sm80")`, rows 3916, 3977) saves a step for sm80 whose gated delta
    rule runs on Rime's chunked launches, lowered for the architecture its trace's abstract device states,
    the A100's 8.0 (row 3885): a mesh's abstract device once stated none, so a native route lowered for an
    H100's and aborted every A100 prepare of a model holding it. A process of its own, which such an abort
    ends."""
    found = process_support.fresh(GATED_DELTA_AHEAD, str(tmp_path), platforms="cpu")
    assert found["generation"] == "sm80"
    assert ("gated_delta_rule", "rime") in {tuple(kernel) for kernel in found["kernels"]}, found
    # Its state checked once, by the start its step is built over (row 16562: checked twice, traced twice).
    assert found["validated"] == 1, found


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
@pytest.mark.parametrize("generation", gate_generations())
def test_a_step_compiled_ahead_with_no_gpu_attached_runs_the_attention_its_gpu_runs(generation):
    """A bf16 training step, its heads 64 wide, compiled ahead for a compile-only GPU of `generation` on this
    host, which has no GPU attached: its attention the route the GPU takes (FlashAttention where the cell
    declares it, its FFI targets lowered for the target the wheel is told, `attention_kernels.flash_target`),
    and Rime's where it is named, lowered here, where a kernel this host could not lower would refuse the step
    (`selection.Unlowerable`; row 4616: every compile ahead's attention once ran as XLA's, and each GPU job
    compiled its own step at run time). A generation whose own route is Rime's compiles that step once:
    named, it is the same program."""
    from dew.nn.kernels.generation import routes
    from dew.training.ahead import compile_ahead

    def attention(*named: str) -> set[str]:
        trainer = fine_tune(MeshSpec().build(gpus(generation)), width=256, dtype="bfloat16")
        with routes() as taken, attended(attention=named[0]) if named else contextlib.nullcontext():
            compile_ahead(trainer, token_rows(VOCAB, BATCH, SEQ_LEN + 1))
        return {route.kernel for route in taken if route.choice == "attention"}

    if attention() != {"rime"}:
        assert attention("rime") == {"rime"}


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


@pytest.mark.parametrize("platform", CUDA_LOWERINGS)
def test_a_hosts_serialized_topology_states_its_gpus_memory_to_the_compiler_it_names(platform, tmp_path):
    """The GPUs a target reads off a host's serialized topology are admitted against the memory that host's
    own state, whichever compiler wrote it: XLA's in its topology's proto, Rime's on each device."""
    from jax.experimental import topologies

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training.ahead import stated_limit

    host, topology = compile_only_gpus("sm90", 2, 40 * 2**30, platform=platform), tmp_path / "topology"
    topology.write_bytes(topologies.TopologyDescription(list(host)).serialize())
    target = AheadTarget("sm90", 2, topology=str(topology), platform=platform)
    assert stated_limit(target.compile_only()) == stated_limit(host)
    [other] = {*CUDA_LOWERINGS} - {platform}
    with pytest.raises(ValueError):
        dataclasses.replace(target, platform=other).compile_only()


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


def test_a_stated_link_is_the_one_a_step_compiled_ahead_records_and_a_handed_run_traces_with(caplog):
    """The saved link carries its bandwidth and peak into a run that states another link."""
    from dew.training.ahead import compile_ahead

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    target = MeshSpec(tensor=2).build(gpus("sm90", 2))
    stated = compile_ahead(latent(target, links=FAST), batch)
    (recorded,) = stated.links.values()
    assert (recorded.bytes_per_second, recorded.flops_per_second, recorded.spread) == (1e18, 1e9, True)
    default = compile_ahead(latent(target), batch)
    assert default.links["tensor"].bytes_per_second is None and stated.program != default.program
    other = {"tensor": Link(1.0, 1.0)}
    with caplog.at_level("WARNING", logger="dew.training.ahead"):
        assert stated.over(other) == stated.over(FAST) == stated.links
    assert len([record for record in caplog.records if record.name == "dew.training.ahead"]) == 1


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


def _cpu_fit(path, count, *, build):
    """A real CPU executable, with only the planning target's hardware facts supplied by the test."""
    import time

    from affine_run import Answering, Counting, dataset
    from test_host_training import assumed_on_cpu

    from dew.decision import Brier
    from dew.nn.kernels.generation import gpu_target
    from dew.training import Inspection, ahead
    from dew.training.distributed import trainer_scope

    fit = {"steps": 3, "eval_every": 2, "log_every": 1, "metrics": (Brier(),)}

    def validation():
        # A one-shot generator per pass. The second, smaller batch needs its own program.
        yield next(Counting())
        if count == 2:
            yield next(Counting(4))

    data = dataset(val=validation)
    # The inspecting run owns the last of two visible devices. Its sampled step, startup inventory
    # and validation metric must follow the same assignment through traced admission.
    with assumed_on_cpu("sm90"), ahead.stand_in_gpus(jax.devices("cpu")[-1:], 2**34) as devices:
        saved = None if build else ahead.AheadOfTime.load(path)
        inspection = Inspection(every=1) if count == 2 else None
        if saved is not None and inspection is not None:
            saved = dataclasses.replace(saved, pretrace_key=None)
        trainer = Trainer(Answering(), optax.sgd(.001), key=0, split=2, mesh=MeshSpec().build(devices),
                          ahead=saved, inspection=inspection)
        if build:
            with trainer_scope(trainer), ahead.stepping_whole():
                plan = trainer._fit_plan(data, **fit)
                trainer._reading(data, steps=3)
                start = trainer._started()
                batch = ahead.step_batch(trainer, next(Counting()))
                planned = trainer._compiled_plan(start.abstract, batch, None, placed=start.placed_variables)
                starts = ahead.started(trainer, start, planned, plan)
                spec = ahead._Targeted(list(devices), "sm90", 2**34, start, None)
                saved = ahead._packaged(trainer, spec, planned, starts, ahead.BuildTarget.of(devices),
                                        gpu_target(), time.perf_counter())
                saved.save(path)
                assert saved.built is not None and saved.built.memory is not None
                assert saved.built.memory >= saved.peak_bytes
            return None
        with _using_inventory(saved, inspected=inspection is not None) as compiles:
            state = trainer.fit(data, **fit)
        assert all(leaf.devices() == set(devices) for leaf in jax.tree.leaves(state.variables))
        if count == 2:
            restored = saved.loaded()
            assert all(leaf.device_set == set(devices) for leaf in jax.tree.leaves(restored.input_shardings))
            with pytest.raises(ValueError):
                saved.loaded(jax.devices("cpu")[:1])
            # An earlier step file kept the device IDs inside JAX's binary alone. Handing it
            # the first CPU here used to fail inside JAX's unpickler after target admission.
            unbound = dataclasses.replace(saved.executable, device_ids=None)
            for earlier in (dataclasses.replace(saved, executable=unbound),
                            dataclasses.replace(saved, probes={unbound.digest: unbound})):
                with pytest.raises(ValueError):
                    ahead.AheadOfTime.read(ahead.filed(earlier), path)
            # So are a programs file's probes, which its load handed no device (`probes_handed`).
            probed = os.path.join(os.path.dirname(path), "probes.dew-aot")
            with open(probed, "wb") as file:
                file.write(ahead.filed(ahead.AheadPrograms(saved.built, {}, tuned=True, at_run=(),
                                                           probes={unbound.digest: unbound})))
            with pytest.raises(ValueError):
                ahead.AheadPrograms.load(probed)
        probes = record(trainer.plan, "plan")["probes"]
        first, *_ = listed(probes, "probes", read=record, what="probes")
        assert "compiled" not in record(first["spent"], "spent")
        return [int(state.updates), first["ahead"], compiles.built + compiles.hits]


@pytest.mark.mesh(devices=2)
def test_programs_built_for_the_host_cpu_load_onto_it_whatever_the_process_lists_first(monkeypatch, tmp_path):
    """Verify target selection and run a file with the persistent cache disabled in another process."""
    from cold_compiles import uncached

    from dew.training.ahead import AheadPrograms, BuildTarget, Executable

    host = jax.devices("cpu")
    x = np.arange(4.0, dtype=np.float32)
    placed = jax.sharding.make_single_device_sharding(host[0])
    with uncached():
        doubled = jax.jit(lambda x: x * 2.0, out_shardings=placed).lower(
            jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=placed)).compile()
    programs = AheadPrograms(BuildTarget.of(host[:1]), {"doubled": Executable.of(doubled)}, tuned=True,
                             at_run=())
    # A local metric runs on its own device even when the loader lists its peer first.
    metric = Executable.of(doubled, target=host[:2])
    answered = metric.loaded(host[1::-1])(x)
    assert answered.devices() == {host[0]}
    np.testing.assert_array_equal(answered, x * 2)
    listed = jax.devices
    # A process listing another device first, the host's first CPU among its CPUs.
    monkeypatch.setattr(jax, "devices", lambda backend=None: listed(backend) if backend else listed()[1:])
    ran = programs.loaded()["doubled"](x)
    assert ran.devices() == {host[0]} and np.asarray(ran).tolist() == [0.0, 2.0, 4.0, 6.0]
    monkeypatch.undo()

    def run(count, mode):
        return process_support.fresh(
            "import json, sys; from test_compile_ahead import _cpu_fit; "
            "print(json.dumps(_cpu_fit(sys.argv[1], int(sys.argv[2]), build=sys.argv[3]=='build')))",
            str(tmp_path / f"step-{count}"), str(count), mode, platforms="cpu",
            flags=process_support.device_flags(count), variables={"JAX_ENABLE_COMPILATION_CACHE": "false"})

    for count in (1, 2):
        run(count, "build")
        updates, loaded, compiled = run(count, "consume")
        assert updates == 3 and loaded
        assert not compiled, compiled


def at_its_plan(plan, probes) -> None:
    """What a user gets of a plan: the fewest microbatches that fit at its rung, which fits. Its rung's
    probes at that split fit and at fewer were refused, whatever order the search compiled them in."""
    rung = ("remat", "head_tile", "head_fused", "xla_defaults", "narrow")
    own = [probe for probe in probes if all(probe[name] == plan[name] for name in rung)]
    assert any(probe["split"] == plan["split"] and probe["fits"] is True for probe in own), own
    assert not any(probe["split"] < plan["split"] and probe["fits"] is True for probe in own), own



@COMPILES_ON_CPU
def test_a_program_compiled_for_a_compile_only_gpu_is_refused_by_the_keeper_not_crashed_on():
    """A program a process compiles at Dew's compile point for a compile-only GPU (`gpus`), as a GPU cell's
    prepare does on its host's CPU, is no program of the process's default backend: the keeper
    (`keeping`) refuses it by name, its executable never loaded, where reading its loaded devices raised
    AttributeError and failed the A100 tier's recurrence cells (rows 7323, 7866, 7867)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.options import owned_program
    from dew.training.ahead import keeping

    placed = jax.ShapeDtypeStruct((3,), jnp.float32, sharding=NamedSharding(
        Mesh(np.asarray(gpus("sm80")), ("data",)), PartitionSpec()))
    with keeping() as programs:
        owned_program(lambda values: values * 2).executable(placed)
    assert programs.kept == {} and len(programs.refused) == 1
