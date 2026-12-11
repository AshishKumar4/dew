"""A training step compiled ahead of time for GPUs this CPU host does not have (`dew.training.ahead`).

The step is compiled by XLA's CUDA backend for compile-only GPUs (the `kernel-compile` extra), the
step `fit` would compile on them, and is held to the step the same trainer compiles on this host's
eight CPU devices: the bytes each device reads and writes are the state's and the batch's shares
under one placement, whichever backend compiles it. What it costs and its executable are XLA's own;
a GPU loads and runs the saved executable (TL-*-compile-ahead-881)."""

import contextlib
import dataclasses
import functools
import itertools
import json
import logging
import os

import lane_environment
import jax
import jax.numpy as jnp
import numpy as np
import optax
import process_support
import pytest
from generation_support import COMPILES_ON_CPU
from kernel_compile import gate_generations
from model_support import TINY_DECODER, attending, memory_limited_to
from token_support import token_rows

from dew._records import listed, record
from dew.nn.kernels.generation import chosen as attended
from dew.nn.sharding import Link
from dew.objectives.lm import LMObjective
from dew.optim import AdamW, OptimConfig
from dew.registry import models
from dew.telemetry.compiles import Compiles
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.targets import AheadTarget

VOCAB, SEQ_LEN, BATCH = 96, 16, 8
TINY_SHARD = 256
LADDER_VOCAB = 16384
"""The vocabulary of `fine_tune`'s step whose need at one microbatch on its own rung exceeds both its need
at two and the rung above's at one (`needing_microbatches`): its head's logits, which a second microbatch
halves and the head's tile cuts, outweigh the 32 MiB workspace cuBLASLt takes for a scanned stack's sliced
layer GEMMs on an H100, which neither lowers (at `VOCAB`, measured on sm90: 34,286,874 B whole and with
its head tiled alike). At 65,536 the fused tiled head, which holds every column of its 128 tokens, needs
more than the step whole."""
TILED_VOCAB, TILED_BATCH = 512, 4096
"""The vocabulary and rows of `fine_tune`'s step whose head the fit ladder's tile bounds (`need_ahead`):
its 65,536 tokens sixteen of the tile's 4096 (`chunked.chunked_tile`), so at 'full' the step whole needs
more untiled than tiled and either more than the tiled step and its offloaded sibling at two microbatches,
which need more untiled too (measured on sm90: untiled 305,891,178 B whole and 153,862,554 B at two;
tiled 199,575,914 B whole, 100,893,594 B at two, the sibling 94,819,226 B). At `BATCH`'s 128 tokens the
fused tiled head holds every column of a tile of all of them, so tiling bounds nothing and needs more."""


def this_gpu() -> tuple[str, int | None, int]:
    """This GPU's own target, whose programs its loader takes (`BuildTarget.held`): its generation, its
    multiprocessors (an H100 PCIe's 114, not the canonical H100's 132) and the memory whose allocator's
    limit is its own (`memory_limited_to`)."""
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
    """The target compiling a run's step ahead into `path` for one GPU of this GPU's own target
    (`this_gpu`), with no topology."""
    from dew.training.targets import AheadTarget

    generation, multiprocessors, memory = this_gpu()
    return AheadTarget(generation=generation, devices=1, path=str(path), capacity_gib=memory / 2**30,
                       multiprocessors=multiprocessors)


def gpus(generation: str, count: int = 1, limit: int = 2**36) -> tuple:
    """`count` compile-only GPUs of `generation` whose stated memory gives their allocator `limit` bytes
    (`memory_limited_to`), 64 GiB unless a test asks less: XLA's own scheduling reads the memory a target
    states, which a GPU's of that size leaves to the step's own needs."""
    from dew.nn.kernels.generation import compile_only_gpus

    return compile_only_gpus(generation, count, memory_limited_to(limit))


def fine_tune(mesh, *, ahead=None, width: int | None = None, split=1, remat=None, inspection=None,
              tracker=None, dtype: str | None = None, vocab: int = VOCAB):
    """A tiny decoder's fine-tuning trainer on `mesh`: its attention the run's kernel (`attending`)."""
    fields = {**TINY_DECODER, **({} if width is None else {"emb_features": width}),
              **({} if remat is None else {"remat": remat}), **({} if dtype is None else {"dtype": dtype})}
    model = models.build("causal_transformer", vocab_size=vocab, **fields, num_kv_heads=2)
    return Trainer(LMObjective(model, SEQ_LEN), optax.adam(1e-3), key=jax.random.key(0), mesh=mesh,
                   advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD), ahead=ahead,
                                            inspection=inspection), split=split, tracker=tracker)


@functools.cache
def need_ahead(generation: str, *, split: int, remat: str | None, tiled: bool = False) -> int:
    """The bytes the fine-tuned step (`fine_tune`) compiled ahead for a compile-only GPU of `generation`
    needs at `split` microbatches and `remat`, its head tiled where asked: the headroom its compile left of
    a room past all (`gpus`' 64 GiB, which states exactly that allocator limit, `memory_limited_to`), taken
    from that room. A cell states its room from such needs, so the plan it claims of a room holds whatever
    the step's GEMM route or workspace makes them; XLA schedules a tighter room's compile for less, so a cell
    states the least room its claim allows and reads its premise from the build's own probes too. Measured
    once a process: the cells that read one need share it (`shared_setup("sm90_full_tiled_needs")`)."""
    from dew.training.ahead import compile_ahead

    room = 2**36
    trainer = fine_tune(MeshSpec().build(gpus(generation, limit=room)), split=split, remat=remat,
                        vocab=TILED_VOCAB)
    if tiled:
        trainer.objective.tile_head()
    ahead = compile_ahead(trainer, token_rows(TILED_VOCAB, TILED_BATCH, SEQ_LEN + 1))
    return room - record(ahead.plan, "plan")["probes"][0]["headroom"]


def capacity_gib(room: int) -> float:
    """`AheadTarget.capacity_gib` for a GPU whose allocator is limited to `room` bytes."""
    return memory_limited_to(room) / 2**30


def _begun(case: str) -> tuple:
    """`case`'s program, the input it compiles over, what its compile is begun over, and an input of
    another abstract value: arrays, begun over themselves; a fresh `jax.random.key`, no one committed to
    its devices, begun over its shape (`shapes_of`, as a fresh fit begins its start), the other a key
    committed to a device."""
    if case == "arrays":
        return lambda x: x * 2, jnp.ones(4), jnp.ones(4), jnp.ones(8)
    from dew.nn.kernels.options import shapes_of

    key = jax.random.key(0)
    return (lambda key: jax.random.normal(key, (4,)), key, shapes_of(key),
            jax.device_put(jax.random.key(1), jax.devices()[0]))


def test_a_bfloat16_decoders_step_compiles_ahead_for_an_a100():
    """A bfloat16 decoder's training step compiles ahead for an A100 (`compile_only_gpus("sm80")`): its
    compile point keys each body's recognition by its equations' parameters, the custom VJP's rules its
    recognized bodies hold among them, which JAX holds unhashable (row 4783's head: "unhashable type:
    'Unhashable'")."""
    from dew.training.ahead import compile_ahead

    trainer = fine_tune(MeshSpec().build(gpus("sm80")), dtype="bfloat16")
    assert compile_ahead(trainer, token_rows(VOCAB, BATCH, SEQ_LEN + 1)).starts


ROOMY = 2**36
"""The bytes a compile-only GPU states (`gpus`' default) where a step's need is measured: room for any of
`fine_tune`'s compiles, so its need does not depend on it (`memory.step_fits`)."""


def _need(split: int, *, up: bool = False) -> int:
    """What `fine_tune`'s step needs beside what a device holds, as its plan's search reads it (`limit -
    headroom`, `memory.step_fits`): compiled ahead at `split` microbatches on its own rung, or with `up` the
    rung above it, its search's first climb (`memory.recompute_more`: the head's tile, before any remat),
    under `ROOMY`."""
    from dew.training.ahead import compile_ahead
    from dew.training.memory import recompute_more

    trainer = fine_tune(MeshSpec().build(gpus("sm90")), split=split, vocab=LADDER_VOCAB)
    if up:
        assert recompute_more(trainer.objective)
    plan = record(compile_ahead(trainer, token_rows(LADDER_VOCAB, BATCH, SEQ_LEN + 1)).plan, "plan")
    return ROOMY - listed(plan["probes"], "probes", read=record, what="probes")[0]["headroom"]


@pytest.fixture(scope="module")
def needing_microbatches(tmp_path_factory) -> int:
    """Bytes a compile-only GPU states for `fine_tune`'s step to need several microbatches at its own rung
    with a rung above it fitting at fewer, read from the step's own compiles (`_need`): the larger of its
    own rung's need at two microbatches and the rung above's whole, where its own rung's need whole is more
    (the scenario's condition, which the step's figures state or the cell says they do not). The needs are
    measured under `ROOMY`, where XLA's scheduler, which reads the memory a target states, may need more
    than under the limit; the admitted search under the limit is the judge (`plan["split"] > 1`, a frontier),
    and where it goes red the three needs are measured again under the limit, never a margin added."""
    with pytest.MonkeyPatch.context() as patch:
        lane_environment.per_test_settings(patch, tmp_path_factory.mktemp)
        patch.setenv("DEW_RUNG_RECORDS", str(tmp_path_factory.mktemp("needs")))
        whole, halves, above = _need(1), _need(2), _need(1, up=True)
    limit = max(halves, above)
    assert whole > limit, (whole, halves, above)
    return limit


@pytest.fixture(scope="module")
def admitted(tmp_path_factory, needing_microbatches):
    """`fine_tune`'s step compiled ahead on GPUs of `needing_microbatches`, its plan kept beside the
    compilation cache as every search keeps its own (`DEW_RUNG_RECORDS`): the records' directory, the
    trainer and its `AheadOfTime`, admitted once for the module, and the limit."""
    from dew.training.ahead import compile_ahead

    records = tmp_path_factory.mktemp("rungs")
    with pytest.MonkeyPatch.context() as patch:
        # The module's own data and Hub caches, as each test's (`own_settings`), its rung records `records`.
        lane_environment.per_test_settings(patch, tmp_path_factory.mktemp)
        patch.setenv("DEW_RUNG_RECORDS", str(records))
        trainer = fine_tune(MeshSpec().build(gpus("sm90", limit=needing_microbatches)), split="auto",
                            vocab=LADDER_VOCAB)
        ahead = compile_ahead(trainer, token_rows(LADDER_VOCAB, BATCH, SEQ_LEN + 1))
    return records, trainer, ahead, needing_microbatches


@pytest.mark.shared_setup("admitted")
def test_compiling_ahead_with_its_frontier_lists_each_rung_above_its_plan_at_fewer_microbatches(
        admitted, monkeypatch):
    """With its frontier asked, a step compiled ahead on GPUs whose memory its plan needs several
    microbatches for reports, past the plan it takes and saves, each rung above it that fits at fewer
    microbatches than every plan before it, at the fewest that fit there (rows 2115, 3108, 3110): the plans
    a run's speed is chosen among on its GPUs (tools/benchmark_step.py times each), the run naming the one it
    takes. A rung at as many microbatches as one below it is none of them. The run is left at its plan. Its
    search starts at the plan admitted before it (`admitted`), kept beside the compilation cache, as a run
    after another starts at its recorded plan: that plan's compile alone, the frontier read above it."""
    from dew.training.ahead import compile_ahead
    from dew.training.memory import recompute_record

    records, _, earlier, limit = admitted
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(records))
    trainer = fine_tune(MeshSpec().build(gpus("sm90", limit=limit)), split="auto", vocab=LADDER_VOCAB)
    ahead = compile_ahead(trainer, token_rows(LADDER_VOCAB, BATCH, SEQ_LEN + 1), frontier=True)
    plan = record(ahead.plan, "plan")
    probes = listed(plan["probes"], "probes", read=record, what="probes")
    # A sibling that offloads what the ladder's top recomputes sits at that top's split (row 1932).
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, remat_record

    offloaded = remat_record(REMAT_POLICIES["minimal_offloaded"])
    frontier = [entry for entry in listed(plan["frontier"], "frontier", read=record, what="frontier")
                if entry["remat"] != offloaded]
    rung = ("split", "remat", "head_tile", "head_fused", "xla_defaults", "narrow")
    admitted_plan = record(earlier.plan, "admitted plan")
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


@pytest.mark.shared_setup("sm90_full_tiled_needs")
@pytest.mark.parametrize("several", [False, True], ids=["one microbatch", "several"])
def test_a_frontier_at_the_ladders_top_lists_its_offloaded_sibling_at_its_last_fit(tmp_path, monkeypatch,
                                                                                    several, scanned_stacks):
    """A step whose plan is the remat ladder's top ('full') lists, past it, the sibling that keeps what
    'minimal' saves in pinned host memory in place of recomputing it ('minimal_offloaded'): as many device
    bytes as 'full', so no fit rung, but another speed, which the GPUs' timing chooses (row 1932). It is
    compiled at the last configuration at 'full' that fit, its head policy put back, whatever head policies
    the frontier then tried at fewer microbatches; and the run, which times nothing, is left at its plan.
    With room for one microbatch, and with room for what two microbatches and the sibling at two need at
    'full', their head tiled, and less than one needs (each measured, `need_ahead`), where the plan's
    compile at one did not fit. Its head tiled from the start, as the fused tiled head's plan beside it
    is: the untiled head's need falls with every microbatch, of which its rows allow any count they divide
    (`planning.splits`), so its own rung fits at some count, and only a step starting at the tiled head has
    a room where 'full' takes two microbatches and the sibling fits. Its stack scanned until row 14457."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, remat_record
    from dew.objectives.base import head_fused_of, head_tile_of
    from dew.training.ahead import compile_ahead
    from dew.training.memory import recompute_record

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "rungs"))
    capacity = 2**30
    if several:
        one, two = (need_ahead("sm90", split=split, remat="full", tiled=True) for split in (1, 2))
        sibling = need_ahead("sm90", split=2, remat="minimal_offloaded", tiled=True)
        capacity = max(two, sibling)
        assert capacity < one, (one, two, sibling)
    trainer = fine_tune(MeshSpec().build(gpus("sm90", limit=capacity)), split="auto", remat="full",
                        vocab=TILED_VOCAB)
    if several:
        trainer.objective.tile_head()
    ahead = compile_ahead(trainer, token_rows(TILED_VOCAB, TILED_BATCH, SEQ_LEN + 1), frontier=True)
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
                                                                      for route in taken})}))
"""
"""A bf16 gated-delta decoder's run compiled ahead for a compile-only A100 by its command's options, as a user
asks it, in a process of its own (`process_support.fresh`): its directory is its argument; it prints the
saved step's generation and every kernel its routes took."""


def test_a_gated_delta_steps_mosaic_kernels_compile_ahead_for_the_gpu_it_targets(tmp_path):
    """A bf16 gated-delta decoder's run compiled ahead for a compile-only A100 by its command
    (`AheadTarget(generation="sm80")`, rows 3916, 3977) saves a step for sm80 whose gated delta
    rule runs its Mosaic GPU recurrence, lowered for the architecture its trace's abstract device states,
    the A100's 8.0 (row 3885): a mesh's abstract device stated none, so Mosaic lowered for an H100's, and
    its `nvvm.elect.sync` failed sm80's LLVM instruction selection and aborted the process, every A100
    prepare of a model with a Mosaic route among them. A process of its own, which such an abort ends."""
    found = process_support.fresh(GATED_DELTA_AHEAD, str(tmp_path), platforms="cpu")
    assert found["generation"] == "sm80"
    assert ("gated_delta_rule", "mosaic_gpu") in {tuple(kernel) for kernel in found["kernels"]}, found


EVERY_TEMPLATE_AHEAD = """
import json, sys
import jax
import optax
from token_support import token_rows

from dew.nn.kernels.generation import chosen, routes
from dew.objectives.lm import LMObjective
from dew.registry import models
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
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
                  advanced=TrainerAdvanced(layout=Layout(min_shard=256)))
with routes() as taken, chosen(attention="template"):
    ahead = compile_ahead(trainer, token_rows(1024, 8, 513))
print(json.dumps({"kernels": sorted({(route.choice, route.kernel) for route in taken})}))
"""
"""A hybrid MoE decoder whose step runs every template, compiled ahead for two compile-only GPUs of a
generation, in a process of its own (`process_support.fresh`): the generation is its argument; it prints
every kernel its routes took."""


@pytest.mark.parametrize("generation", gate_generations(by_facts=True))
def test_a_step_running_every_template_compiles_ahead_over_two_compile_only_gpus(generation):
    """A bf16 hybrid decoder's training step, a gated delta net's layer beside attention and a routed
    experts' feed-forward under RMS norms and SwiGLU, its dense feed-forward wide enough that a kernel
    gradient's last wave balances (`tail.balanced`), compiled ahead for two compile-only GPUs of
    `generation` over an FSDP mesh: every template it runs (the attention template's mainloop, the gated
    delta rule's Mosaic GPU recurrence, the grouped matmul's Mosaic GPU mainloop) derives, lowers and
    compiles there, one generation of those whose launches take the same bundles at the same shared memory
    (`gate_generations`' `by_facts`), whose templates compile alike. A derivation, a selector or a rewrite
    that computes a constant eagerly under the step's mesh places it on devices that run nothing here and
    fails the compile ("'Executable' has no 'local_devices'": the balanced tail's walk, 6be12fce5b1; the
    algebra's masks, b520fda9c59)."""
    found = process_support.fresh(EVERY_TEMPLATE_AHEAD, generation, platforms="cpu")
    kernels = {tuple(kernel) for kernel in found["kernels"]}
    assert {("attention", "template"), ("gated_delta_rule", "mosaic_gpu"),
            ("grouped_matmul", "mosaic")} <= kernels, kernels


@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("implementation", ["auto", "template"])
@pytest.mark.parametrize("generation", gate_generations(
    scoped=True, tpu=True, needs=lambda family, architecture: family.issues_in_consumers))
def test_a_step_compiled_ahead_with_no_gpu_attached_runs_the_attention_its_gpu_runs(generation,
                                                                                    implementation):
    """A training step compiled ahead for a compile-only GPU of `generation` on this host, which has no GPU
    attached: its attention the route the GPU takes ('auto': FlashAttention where the cell declares it, its
    FFI targets lowered for the target the wheel is told, `attention_kernels.flash_target`; the template
    where named), lowered here, where a kernel this host could not lower would refuse the step
    (`selection.Unlowerable`; row 4616: every compile ahead's attention once ran as XLA's, and each GPU job
    compiled its own step at run time)."""
    from dew.nn.kernels.generation import routes
    from dew.training.ahead import compile_ahead

    trainer = fine_tune(MeshSpec().build(gpus(generation)))
    named = contextlib.nullcontext() if implementation == "auto" else attended(attention=implementation)
    with routes() as taken, named:
        compile_ahead(trainer, token_rows(VOCAB, BATCH, SEQ_LEN + 1))
    if implementation == "template":
        assert {route.kernel for route in taken if route.choice == "attention"} == {"template"}


@pytest.mark.usefixtures("libtpu_shared")
def test_a_configured_run_compiles_its_step_ahead_for_a_tpu_topology_with_its_stated_links(tmp_path):
    """`AheadTarget.generation` names a TPU topology as well as a CUDA generation: the run
    compiles its first step for that topology's compile-only devices here, through the plan a run takes,
    and writes it as any step compiled ahead (ledger 2551). The links it compiles with are the run's own
    (`diagnostics.links`), which the step records (ledger 2552)."""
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
        run.lower(AheadTarget(generation="v5e:2x2", devices=4, path=str(path)))
    assert ended.value.code == 0
    saved = AheadOfTime.load(path)
    assert (saved.generation, saved.devices) == ("v5e", 4) and saved.peak_bytes > 0
    assert saved.links["tensor"].bytes_per_second == 4.5e11
    assert not runs.exists()


CLOCKED = ["--trainer.examples", "48", "--trainer.eval-every", "3", "--trainer.checkpoint-every", "3",
           "--trainer.multi-host", "False", "--trainer.compilation-cache-dir", "None",
           "--trainer.cooldowns.at", "50%", "--trainer.cooldowns.length", "25%",
           "--optim.lr", "0.001", "optim.schedule:linear"]
"""The clocked decision run's flags (the clocked GPU cell's): its tickets stream, of no record count, so its
evaluations and checkpoints are counted in steps (ledger 3153)."""


def a_clocked_run_with_a_cooldown_trains_from_its_step_compiled_ahead_compiling_no_other(tmp_path):
    """A GPU flow's cell (tests/test_gpu_training.py; it trains from a step compiled ahead on this host's own
    GPU): a decision run on the examples clock under a schedule over the run, with a cooldown, compiled
    ahead for this GPU's generation (`RunConfig.lower`) and then handed
    the step it saved (`--trainer.ahead`), trains from that step through its cooldown's branch, its last
    window's too, and compiles no step program of its own: each batch it steps closes its window as the
    one it compiled ahead over did (ledgers 2434, 2527)."""
    from run_kinds import decision

    from dew.decision.config import DecisionRunConfig
    from dew.training.ahead import CompiledAhead

    runs, path = tmp_path / "runs", tmp_path / "step.dew-aot"
    default = decision(tmp_path, drawn=False)
    stated = ["--trainer.checkpoint-dir", str(runs), *CLOCKED]
    # This GPU's own target, its multiprocessors as it counts them (an H100 PCIe's 114).
    compiling = DecisionRunConfig.cli(["--trainer.name", "ahead", *stated], default=default)
    with pytest.raises(CompiledAhead):
        compiling.lower(this_gpus_ahead(path))
    handed = DecisionRunConfig.cli(["--trainer.name", "handed", *stated, "--trainer.ahead", str(path)],
                                   default=default)
    with Compiles("step") as compiles:
        state = handed.run()
    assert compiles.count == 0 and int(state.updates) > 0


def a_run_handed_an_untuned_file_by_its_command_compiles_its_own(tmp_path, monkeypatch):
    """A GPU flow's cell (tests/test_gpu_training.py): a decision run compiled ahead through its command line
    for this GPU's own target (its generation, multiprocessors and memory; no topology: XLA's untuned
    program) and then handed the file (`--trainer.ahead`), its XLA_FLAGS leaving the autotuner on as a user's
    do, does not run the file's programs: it compiles its own step on the GPU and trains, said once as an
    untuned file (`AheadOfTime.runnable`, `UNTUNED`, UB-4792-AHEAD-TIME)."""
    from lane_environment import without_flags
    from run_kinds import decision

    from dew._devices import xla_flag
    from dew.decision.config import DecisionRunConfig
    from dew.training.ahead import UNTUNED, CompiledAhead

    runs, path = tmp_path / "runs", tmp_path / "step.dew-aot"
    default = decision(tmp_path, drawn=False)
    stated = ["--trainer.checkpoint-dir", str(runs), *CLOCKED]
    # The autotuner left on from the compile ahead on, as a user's flags leave it: XLA's flags are part of a
    # step's target (`BuildTarget.flags`), which the run handed it holds to its own.
    flags = without_flags(os.environ.get("XLA_FLAGS", ""), "--xla_gpu_autotune_level")
    monkeypatch.setenv("XLA_FLAGS", flags)
    assert xla_flag("xla_gpu_autotune_level") is None
    # This GPU's own target, so the file differs from what the run compiles by its tuning alone.
    with pytest.raises(CompiledAhead) as compiled:
        DecisionRunConfig.cli(["--trainer.name", "ahead", *stated],
                              default=default).lower(this_gpus_ahead(path))
    assert not compiled.value.ahead.tuned
    handed = DecisionRunConfig.cli(["--trainer.name", "handed", *stated, "--trainer.ahead", str(path)],
                                   default=default)
    said: list[logging.LogRecord] = []
    heard = logging.Handler(logging.WARNING)
    heard.emit = said.append
    logging.getLogger("dew.training.ahead").addHandler(heard)
    try:
        with Compiles("step") as compiles:
            state = handed.run()
    finally:
        logging.getLogger("dew.training.ahead").removeHandler(heard)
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
    """Row 1900: a step that pools four microbatches into a commit, compiled ahead for a GPU, holds beyond the
    step that commits each one its window's gradient sum, a value a parameter in the parameter's dtype, among
    its arguments, and no more temporaries than one microbatch's activations, nor more at its peak, outputs
    included, as XLA's memory analysis of both programs states them. A resident copy of the parameters, a
    second gradient buffer or a narrow copy kept beside the sum, each two bytes a parameter or more, exceeds
    that: row 1661's 14 GB on a 4B run surfaced only on a GPU, and this finds its kind on a CPU host. Its need
    holds the window its builder outputs twice at most (row 12400)."""
    from dew.training.ahead import compile_ahead

    model = models.build("causal_transformer", vocab_size=VOCAB, **WIDE_MLP, num_kv_heads=2, dtype=dtype)

    def ahead(accumulation: int, rows: int):
        trainer = Trainer(LMObjective(model, SEQ_LEN), OptimConfig(optimizer=AdamW(), lr=1e-3),
                          key=jax.random.key(0), mesh=MeshSpec().build(gpus(generation)),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD)),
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
    # Its temporaries beside the committing step's: fewer than the smallest buffer the cell catches, a narrow
    # copy's two bytes a parameter (XLA's schedule for a stated memory may hold a microbatch's working set
    # longer, so not one microbatch's activations).
    narrow = 2 * sum(leaf.size for leaf in jax.tree.leaves(shapes))
    assert window.temp_bytes - one.temp_bytes < narrow
    # Its whole peak, outputs aliasing no argument: the sum and rows beside the step's, less a narrow copy.
    assert window.peak_bytes - one.peak_bytes < gradient + held + narrow
    (built,) = [window.starts[digest].memory for digest in set(window.starts) - set(one.starts)
                if window.starts[digest].memory.argument == 0]
    assert window.built.memory - one.built.memory <= 2 * built.output + held + narrow


def a_step_compiled_ahead_and_saved_runs_on_its_gpu_in_the_run_s_place(tmp_path):
    """A step compiled ahead for one compile-only GPU of this GPU's own target (`this_gpus`), saved,
    and loaded again, runs on this GPU in the place of the run's own compile of it: handed the arguments the
    run's step is (the state the trainer places, the batch, the first part), it makes outputs of
    the same tree, shapes, dtypes and placements, the same step and microstep counters, a finite
    loss, and parameters it has updated. Its floats are not held to the run's own bit for bit: XLA
    tunes a GEMM's algorithm on the GPU it compiles on and takes its default with none attached."""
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


@attending("xla")
def a_run_handed_its_step_compiled_ahead_trains_from_it_on_its_gpu(tmp_path):
    """A step compiled ahead for one compile-only GPU of this GPU's own target (`this_gpus`), saved and handed
    to the run (`TrainerAdvanced(ahead=...)`), is the program the run lowers its first step to, and the run
    trains from it, its plan's first compile the step compiled ahead: its steps advance and its parameters
    move (row 1915). Its update accumulated over two microbatches, it compiles no program of its own past its
    start's through its first step, its optimizer's commit the file's (row 16172: no commit compiled apart).
    A wider model's step for this GPU is another program, refused. The model's attention takes XLA's path,
    which a step compiled with no GPU attached traces too."""
    from dew.nn.kernels.generation import chosen
    from dew.telemetry.compiles import Compiles
    from dew.training.ahead import AheadOfTime, compile_ahead

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    with chosen(narrow_copies="off"):
        for name, width in (("step", None), ("wide", 48)):
            compile_ahead(fine_tune(MeshSpec().build(this_gpus()), width=width, split=2),
                          batch).save(tmp_path / f"{name}.dew-aot")
        here = MeshSpec().build(jax.devices()[:1])
        run = fine_tune(here, ahead=AheadOfTime.load(tmp_path / "step.dew-aot"), split=2)
        initial = jax.tree.leaves(run.initial_state().variables["params"])
        with Compiles(None) as compiles:
            state = run.fit(batch, steps=2, log_every=1)
        other = fine_tune(here, ahead=AheadOfTime.load(tmp_path / "wide.dew-aot"), split=2)
        with pytest.raises(ValueError):
            other.fit(batch, steps=1, log_every=1)
    first, *_ = listed(record(run.plan, "plan")["probes"], "probes", read=record, what="probes")
    assert int(state.step) == 2 and first["ahead"] is True
    # Its start's own programs (its state's initializer, its data's draws) aside, no step and no commit
    # (`_candidates.commit_program`'s `committing`) compiles: the file's step holds its commit.
    compiled = [program.called for program in compiles.programs if program.kind == "compiled"]
    assert not [name for name in compiled if "step" in name or "committing" in name], compiled
    assert any(not np.array_equal(np.asarray(new), np.asarray(old))
               for new, old in zip(jax.tree.leaves(state.variables["params"]), initial, strict=True))


def a_watched_run_handed_its_steps_compiled_ahead_compiles_neither(tmp_path):
    """A GPU flow's cell (tests/test_gpu_training.py): a run that inspects, handed its step and sampled step
    compiled ahead for this host's own GPU, takes both (`taken`) and compiles no step program on its GPU
    (`Compiles`): its first plan's compile is the step compiled ahead, and it trains from it (train 332's
    review)."""
    from dew.nn.kernels.generation import chosen
    from dew.telemetry.compiles import Compiles
    from dew.training import Inspection
    from dew.training.ahead import AheadOfTime, compile_ahead

    batch, watched = token_rows(VOCAB, BATCH, SEQ_LEN + 1), Inspection(every=1)
    with chosen(narrow_copies="off"):
        compile_ahead(fine_tune(MeshSpec().build(this_gpus()),
                                inspection=watched), batch).save(tmp_path / "step.dew-aot")
        run = fine_tune(MeshSpec().build(jax.devices()[:1]), inspection=watched,
                        ahead=AheadOfTime.load(tmp_path / "step.dew-aot"))
        with Compiles("step") as compiles:
            state = run.fit(batch, steps=1, log_every=1)
    first, *_ = listed(record(run.plan, "plan")["probes"], "probes", read=record, what="probes")
    assert int(state.step) == 1 and first["ahead"] is True and compiles.count == 0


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
                   advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD), ahead=ahead, links=links),
                   checkpoints=checkpoints)


def test_a_step_compiled_ahead_records_the_links_its_program_was_decided_by():
    """A latent-attention step compiled ahead over a tensor axis of two compile-only GPUs, which no
    process holds to measure, spreads no projection over it and records that link
    (`AheadOfTime.links`); the same step over a link that spreads one is another program, which a run
    on GPUs that measure such a link would lower in its place (row 2229)."""
    from dew.training.ahead import compile_ahead

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    target = MeshSpec(tensor=2).build(gpus("sm90", 2))
    saved = compile_ahead(latent(target), batch)
    assert saved.links["tensor"].bytes_per_second is None
    assert compile_ahead(latent(target, links=FAST), batch).program != saved.program


def test_a_stated_link_is_the_one_a_step_compiled_ahead_records_and_a_handed_run_traces_with(caplog):
    """A step compiled ahead over a link its trainer states, as `diagnostics.links` states one, records
    that link whole, bandwidth and peak, and is the program a stated link spreads by; a run
    handed it that states another traces with the step's, and says so once (train 300's review: the
    step recorded the bandwidth alone, so a run stating the same link traced with its own peak)."""
    from dew.training.ahead import compile_ahead

    batch = token_rows(VOCAB, BATCH, SEQ_LEN + 1)
    target = MeshSpec(tensor=2).build(gpus("sm90", 2))
    stated = compile_ahead(latent(target, links=FAST), batch)
    (recorded,) = stated.links.values()
    assert (recorded.bytes_per_second, recorded.flops_per_second, recorded.spread) == (1e18, 1e9, True)
    assert stated.program != compile_ahead(latent(target), batch).program
    other = {"tensor": Link(1.0, 1.0)}
    with caplog.at_level("WARNING", logger="dew.training.ahead"):
        assert stated.over(other) == stated.over(FAST) == stated.links
    assert len([record for record in caplog.records if record.name == "dew.training.ahead"]) == 1


def a_run_handed_a_step_compiled_ahead_traces_with_the_links_it_was_compiled_with(tmp_path):
    """A run on two GPUs whose link would spread a projection (`FAST`), handed a step compiled ahead
    over compile-only GPUs that spread none, traces with the link the step records and trains from it,
    rather than lowering another program and refusing it; resumed from its checkpoint without the step,
    it traces with that link again, not one it measures (row 2229)."""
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


@pytest.mark.mesh(devices=2)
def test_programs_built_for_the_host_cpu_load_onto_it_whatever_the_process_lists_first(monkeypatch):
    """Programs compiled ahead for the host's CPU (`BuildTarget.cpu`) load onto the host's first CPU
    (`BuildTarget.own_devices`) in a process whose devices list another first, as a GPU's process lists its
    GPUs before the CPUs it holds beside them: loaded onto the process's first devices, a CPU's program went
    to them (row 8376's CPU-placed arms, `reference_error.ahead_arm(host=True)`)."""
    from dew._cache import uncached
    from dew.training.ahead import AheadPrograms, BuildTarget, Executable

    host = jax.devices("cpu")
    x = np.arange(4.0, dtype=np.float32)
    placed = jax.sharding.make_single_device_sharding(host[0])
    # Compiled here, as every program compiled ahead is (`compile_programs`): one XLA loaded from the
    # persistent cache serializes without its kernels, and loading it fails ("Function ... not found").
    with uncached():
        doubled = jax.jit(lambda x: x * 2.0, out_shardings=placed).lower(
            jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=placed)).compile()
    programs = AheadPrograms(BuildTarget.of(host[:1]), {"doubled": Executable.of(doubled)}, tuned=True,
                             at_run=())
    listed = jax.devices
    # A process listing another device first, the host's first CPU among its CPUs.
    monkeypatch.setattr(jax, "devices", lambda backend=None: listed(backend) if backend else listed()[1:])
    ran = programs.loaded()["doubled"](x)
    assert ran.devices() == {host[0]} and np.asarray(ran).tolist() == [0.0, 2.0, 4.0, 6.0]


def at_its_plan(plan, probes) -> None:
    """What a user gets of a plan: the fewest microbatches that fit at its rung, which fits. Its rung's
    probes at that split fit and at fewer were refused, whatever order the search compiled them in."""
    rung = ("remat", "head_tile", "head_fused", "xla_defaults", "narrow")
    own = [probe for probe in probes if all(probe[name] == plan[name] for name in rung)]
    assert any(probe["split"] == plan["split"] and probe["fits"] is True for probe in own), own
    assert not any(probe["split"] < plan["split"] and probe["fits"] is True for probe in own), own

@pytest.mark.shared_setup("admitted")
def test_compiling_ahead_on_gpus_its_plan_needs_microbatches_for_admits_it(admitted):
    """A step compiled ahead on GPUs whose memory its plan needs several microbatches for searches for its
    plan, the fewest microbatches that fit, which fits (`at_its_plan`), and saves it, the run left at its
    plan; the plan states the limit it was made against, its GPUs' stated memory at the share their loading
    run takes (`pool_record`). Compiled on compile-only GPUs outside a prepare into the cache, it is XLA's
    untuned program, which its record says (`AheadOfTime.tuned`, `compiling.autotuned`)."""
    from dew._devices import pool_share
    from dew.training.memory import recompute_record

    _, trainer, ahead, limit = admitted
    plan = record(ahead.plan, "plan")
    probes = listed(plan["probes"], "probes", read=record, what="probes")
    assert plan["split"] > 1
    at_its_plan(plan, probes)
    assert trainer.plan == ahead.plan and recompute_record(trainer.objective) == plan["remat"]
    pool = record(plan["pool"], "pool")
    assert pool["source"] == "compile_only" and pool["share"] == pool_share()
    assert pool["limit"] == limit
    assert not ahead.tuned and plan["autotuned"] is False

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
