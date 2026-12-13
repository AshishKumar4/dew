"""A step over several GPUs re-gathers no sharded weight to fit them: its plan fits it by Dew's own ladder,
XLA's rematerialization pass off (`dew.training.memory.COLLECTIVES`, row 1307)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import generation
from dew.nn.kernels.generation import compile_only_gpus
from dew.objectives.lm import LMObjective
from dew.telemetry.instrumentation import collective_overlap
from dew.training import MeshSpec, Trainer
from dew.training.ahead import compile_ahead

ROWS, LENGTH = 4, 2048
"""The step's rows and their tokens."""


def compiled(memory: int):
    """A four-layer decoder's step, its compute bf16, over four compile-only H100s split fsdp 2 by tensor 2,
    each stating `memory` bytes, compiled ahead as a run on them plans it, its narrow copies off: the step
    held as it compiled (`AheadOfTime`) and the executable."""
    model = CausalTransformer(vocab_size=32000, emb_features=1024, num_layers=4, num_heads=8, num_kv_heads=4,
                              head_dim=128, mlp_features=4096, max_seq_len=LENGTH, dtype=jnp.bfloat16)
    trainer = Trainer(LMObjective(model, seq_len=LENGTH), optax.adamw(1e-4), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=2, tensor=2), split=1, checkpoints=None, tracker=None)
    trainer.device_mesh = trainer.mesh.build(list(compile_only_gpus("sm90", 4, memory)))
    # No narrow copies, which a plan drops where its room is short: one program at any room.
    with generation.chosen(narrow_copies="off"):
        ahead = compile_ahead(trainer, {"text": np.zeros((ROWS, LENGTH + 1), np.int32)})
    return ahead, trainer.executable


def test_a_tensor_parallel_step_at_its_rooms_edge_gathers_what_it_gathers_with_room_to_spare():
    """With less room, the sharded step must keep its computation and overlap without gathering
    weights again. Count one transfer per asynchronous pair in the executable's actual schedule."""
    roomy, spared = compiled(80 * 2 ** 30)
    ahead, executable = compiled(int(1.2 * (roomy.temp_bytes + roomy.argument_bytes)))
    assert ahead.plan["remat"] is None, ahead.plan["remat"]
    def transfers(step):
        moving = collective_overlap(step)
        for kind in ("all-gather", "reduce-scatter"):
            assert any(op.kind == kind and op.overlapped for op in moving), kind
        return sorted(op.bytes for op in moving if op.kind == "all-gather")

    gathered = transfers(executable)
    assert gathered == transfers(spared)
    dumped = iter((executable.as_text() or "").splitlines())
    assert transfers(dumped) == gathered


def test_a_gpu_steps_options_run_its_dots_apart_where_measured_faster_and_its_expert_collectives_alone(
        monkeypatch):
    """A full training step's options on a GPU (`step_compiler_options`) turn XLA's dot merger off, its dots
    that share an input run apart, where a step measured faster so or none measured (an RTX 4080's, sm89; a
    B200's, sm100), and leave XLA's default where its steps measured on par either way (an A100's and an
    H100's, `GpuTarget.dot_merger`, row 15446). A step over several GPUs whose mesh splits experts runs its
    collectives one at a time, another's two at once, and a run stating its own limit keeps it
    (`OVERLAP_LIMIT`, row 16534: an expert exchange inside a loop's conditional overlapped an outer one on
    their communicator's one barrier). Its all-gathers combine up to its largest layer's split parameters
    (`gathered_layer_bytes`) but a table the layer reads rows of (an engram's n-gram table, its first axis
    the vocabulary's), never gathered whole, under a loop that gathers its block for its passes too: grown a
    hundredfold, it gathers what it gathered (row 16550: a layer's lookup table raised the threshold past
    every layer's gathers)."""
    from jax.sharding import AbstractMesh

    from dew.batch import unboxed
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.engram import Engram
    from dew.nn.hyper_connections import HyperConnections
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.nn.sharding import boxed
    from dew.training import Layout
    from dew.training.memory import gathered_layer_bytes, step_compiler_options, step_options

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2, mlp_features=64,
                              max_seq_len=16)
    objective = LMObjective(model, 16)

    def merger(target: str) -> object:
        with generation.assumed(target):
            return dict(step_compiler_options(objective, 1024, frozen=False, devices=1) or {}).get(
                "xla_gpu_dot_merger_threshold_mb")

    assert {target: merger(target) for target in ("sm80", "sm89", "sm90", "sm100")} == {
        "sm80": None, "sm89": 0, "sm90": None, "sm100": 0}

    limit = "xla_gpu_experimental_parallel_collective_overlap_limit"

    def overlap(**axes: int) -> object:
        with generation.assumed("sm90"):
            options = step_options(objective, {"text": np.zeros((8, 17), np.int32)}, {},
                                   AbstractMesh(tuple(axes.values()), tuple(axes)))
        return dict(options or {}).get(limit)

    assert (overlap(fsdp=8), overlap(expert=4, fsdp=2)) == (2, 1)

    mesh = MeshSpec(fsdp=2).build(list(compile_only_gpus("sm90", 2, 2 ** 36)))

    def gathered(buckets: int, loop: Loop | None = None) -> tuple[int | None, int]:
        lookup = Engram(layer_ids=(1,), num_embeddings=(), max_ngram_size=3, vocab_size=buckets, n_heads=2,
                        head_dim=4, compressed_vocab_size=64)
        engrammed = LMObjective(model.clone(num_layers=2, engram=lookup, loop=loop, hyper_connections=(
            HyperConnections(hc_mult=2, head="weighted"))), 16)
        shapes = unboxed(jax.eval_shape(engrammed.init, jax.random.key(0)))
        with boxed(engrammed.parameter_axes):
            placement = Layout(min_shard=1).shardings(mesh, shapes)
        placed = jax.tree.map(lambda leaf, laid: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=laid),
                              shapes, placement)
        table = sum(leaf.size for path, leaf in jax.tree_util.tree_flatten_with_path(shapes)[0]
                    if jax.tree_util.keystr(path).endswith("['engram']['embed']['embedding']"))
        return gathered_layer_bytes(engrammed, placed), table

    # A loop gathering its block's weights for its passes keeps the table's rows sharded all the same.
    for loop in (None, Loop(2, step_norm=False, gathered=True, rule=ResidualReads(1, TimeReads(3)))):
        (small, rows), (large, more) = gathered(16, loop), gathered(4096, loop)
        assert more > 100 * rows and small is not None and large == small, loop

    monkeypatch.setenv("XLA_FLAGS", f"--{limit}=3")
    assert overlap(expert=4, fsdp=2) is None

