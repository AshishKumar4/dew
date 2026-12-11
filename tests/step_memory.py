"""The ordering rule's guard (rows 6027, 6471): the step users run, `dew.training.Trainer`'s, over a decoder
of every registered mixer (`dew.registry.mixers`) and of attention blocks holding each
feature's parameters (`FEATURES`), its figures read from the programs' own trees (`step_bytes`) and its bound
asserted by `holds`. Its cases (`cases`) are tests/test_step_memory.py's, which CI cuts among its tasks by
their recorded seconds, so none outruns one task's deadline and a mixer the registry gains is guarded."""

import math

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.distributed.placement import Layout
from dew.mesh import DEFAULT_RULES
from dew.nn.kernels import generation
from dew.optim import AdamW
from dew.training import TrainerAdvanced

MIXER_ROWS, MIXER_LENGTH, MIXER_WIDTH, MIXER_HEAD = 2, 2048, 512, 64


STEP_LAYOUT = Layout(min_shard=MIXER_WIDTH)
"""The trainer's layout for the guard's decoders: its parameters split over the data axis wherever a dimension
is `MIXER_WIDTH` or more, as a run's are."""


def step_bytes(kind: str, layers: int, feature: str = "plain", copies: bool = True) -> dict[str, int]:
    """A device's bytes in the step users run (`dew.training.Trainer`, compiled ahead on two compile-only
    H100s splitting its rows, AdamW's update after the backward), of a `layers`-deep decoder of the
    registered mixer `kind`, its blocks of `feature` (`FEATURES`), every block rematerialized whole, in bf16
    over fp32 parameters, 512 wide over rows of 2,048 tokens, with the trainer's narrow copies or without
    them (`chosen(narrow_copies='off')`): what its buffers hold beside its arguments at its peak, as XLA's
    heap simulation states it (`AheadOfTime.live_bytes`), its temporaries' one allocation (that, with the
    room their packing takes), its arguments and outputs; what its forward saves for its reverse
    (`model_support.saved_past_arguments`: each block's input, the residual stream and any state a block
    passes the next), a device's share of its rows; and its gradients' bytes as the update reads them, each
    parameter's shard where the layout places it (`Layout.shardings`) in the dtype its gradient takes (its
    narrow copy's, `program_reads`', or its own), which a step whose update runs after its backward holds
    until the update reads them. Its fields beyond the defaults are test_mixers' (`KIND_FIELDS`), but its
    heads' width the model's (`MIXER_HEAD`), a QSA indexer's turned by the layer's rotary."""
    from model_support import saved_past_arguments
    from test_mixers import KIND_FIELDS
    from token_support import token_rows

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.objectives.lm import LMObjective
    from dew.optim import OptimConfig
    from dew.registry import mixers
    from dew.training import MeshSpec, Trainer
    from dew.training.ahead import compile_ahead
    from dew.training.narrow import program_reads

    devices = 2
    fields, overrides = KIND_FIELDS.get(kind, ({}, {}))
    fields = {**fields, **({"indexer_head_dim": MIXER_HEAD} if "indexer_head_dim" in fields else {})}
    model = CausalTransformer(**{"vocab_size": 512, "emb_features": MIXER_WIDTH, "num_layers": layers,
                                 "num_heads": 8, "head_dim": MIXER_HEAD, "mlp_features": 4 * MIXER_WIDTH,
                                 "max_seq_len": MIXER_LENGTH, "dtype": "bfloat16",
                                 "remat": REMAT_POLICIES["full"], "mixer": mixers.build(kind, **fields),
                                 **overrides, **features()[feature]})
    trainer = Trainer(LMObjective(model, MIXER_LENGTH),
                      OptimConfig(optimizer=AdamW(), lr=1e-3).build(None), key=jax.random.key(0),
                      mesh=MeshSpec().build(compile_only_gpus("sm90", devices, 2**36)),
                      advanced=TrainerAdvanced(layout=STEP_LAYOUT),
                      split=1)
    with generation.chosen(**({} if copies else {"narrow_copies": "off"})):
        ahead = compile_ahead(trainer, token_rows(512, MIXER_ROWS, MIXER_LENGTH + 1))
    tokens = jnp.zeros((MIXER_ROWS, MIXER_LENGTH), jnp.int32)
    # The model's tree as the trainer's start drew it (`Objective.drawn_shapes`, recorded by its trace), not
    # traced again (13 s of a 4-block sparse decoder's case, rows 6766 on).
    variables = trainer.objective.model_variables(trainer.objective.drawn_shapes())

    def loss(params, constants, tokens):
        return jnp.sum(jnp.asarray(model.apply({"params": params, **constants}, tokens), jnp.float32))

    constants = {key: value for key, value in variables.items() if key != "params"}
    # Traced for the GPU the step was compiled for (`AheadOfTime.target`: the generation's at the memory its
    # compile-only devices state, any GPU of it, `portable`), whose derivations and launches the step's trace
    # keyed: the generation's canonical target (an H100 of 80 GB) built each of them again (rows 6766, PF03:
    # twelve derivations, about 8 s of a sparse case).
    with generation.assumed(ahead.target or "sm90", portable=True), nn.logical_axis_rules(DEFAULT_RULES):
        # The model traced once, its program replayed for both reads: what its backward saves and what
        # it casts narrower (a decoder's trace is seconds of a case, rows 6766 on).
        closed = jax.make_jaxpr(loss)(variables["params"], constants, tokens)

        def replayed(params, constants, tokens):
            return jax.core.eval_jaxpr(closed.jaxpr, closed.consts,
                                       *jax.tree.leaves((params, constants, tokens)))[0]

        saved = sum(aval.size * aval.dtype.itemsize
                    for aval in saved_past_arguments(replayed, variables["params"], constants, tokens))
        paths = program_reads(closed, variables["params"]).casts if copies else {}
    placement = STEP_LAYOUT.shardings(trainer.device_mesh, {"params": variables["params"]})["params"]
    leaves = jax.tree_util.tree_leaves_with_path(variables["params"])
    gradients = sum(math.prod(sharding.shard_shape(leaf.shape))
                    * jnp.dtype(paths.get(tuple(key.key for key in path), leaf.dtype)).itemsize
                    for (path, leaf), sharding in zip(leaves, jax.tree.leaves(placement), strict=True))
    # A decoder layer's weight gradients whole, before their reduce-scatter, in the widest dtype the step
    # forms them in (its own, float32 masters' where a layer reads a narrow copy of them).
    layer = variables["params"].get("layers_0", {})
    unreduced = sum(leaf.size * jnp.dtype(leaf.dtype).itemsize for leaf in jax.tree.leaves(layer))
    return {"live": ahead.live_bytes - ahead.argument_bytes, "temp": ahead.temp_bytes,
            "argument": ahead.argument_bytes, "output": ahead.output_bytes, "alias": ahead.alias_bytes,
            "saved": saved // devices, "gradients": gradients, "unreduced": unreduced,
            **interior_collectives(trainer.executable, layers)}


def interior_collectives(executable, layers: int) -> dict[str, int]:
    """The weight all-gathers and gradient reduce-scatters of an interior layer of a `layers`-deep decoder's
    step (`layers_1` to the one before its last, by the names JAX traced them under), and those its schedule
    runs beside no launch (`collective_overlap`): synchronous, or a start its done follows at once. A first
    layer's gathers and a last layer's reduce-scatters may wait on nothing to run beside."""
    import re

    from dew.telemetry.instrumentation import collective_overlap

    def interior(traced) -> bool:
        found = {int(index) for name in traced for index in re.findall(r"layers_(\d+)", name.op_name)}
        return bool(found) and all(0 < index < layers - 1 for index in found)
    moving = [found for found in collective_overlap(executable)
              if found.kind in ("all-gather", "reduce-scatter") and interior(found.traced)]
    return {"interior": len(moving), "exposed": sum(not found.overlapped for found in moving)}


FEATURES = ("plain", "sinks", "biases", "ngpt", "experts")
"""The parameters a block holds beside its mixer's and its MLP's, each through a custom reverse mode of its
own: none, an attention's sinks (gpt-oss's: `attention_sinks`), its projections' biases stored fp32 (the
once-rounded biased product's tangent, `dense._widened`), nGPT's rates and gains (`ngpt`) and a mixture of
experts' expert projections (`moe.expert_projection`)."""


def features() -> dict[str, dict]:
    """Each of `FEATURES`' decoder fields."""
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.ngpt import NGPT

    return {"plain": {}, "sinks": {"attention_sinks": True},
            "biases": {"attention_bias": True, "mlp_bias": True},
            "ngpt": {"ngpt": NGPT(std=0.02, alpha=0.05), "pre_norms": False, "qk_norm": False},
            "experts": {"mixture": Mixture(experts=4, top_k=2)}}


def cases() -> list[tuple[str, str]]:
    """Every registered mixer's plain blocks, and the attention mixer's blocks of each of `FEATURES`'
    parameters."""
    from dew.registry import mixers

    return ([(kind, "plain") for kind in sorted(mixers.paths)]
            + [("attention", feature) for feature in FEATURES[1:]])


def holds(kind: str, feature: str, copies: bool) -> None:
    """The step users run (`dew.training.Trainer`, its update after its backward) over a decoder of the
    registered mixer `kind` in blocks holding `feature`'s parameters (`FEATURES`), every block rematerialized,
    on two compile-only H100s splitting its rows, with the trainer's narrow copies or without them (`copies`):
    what a device's buffers hold beside its arguments at the step's peak (XLA's heap simulation, apart from
    the room its temporaries' packing takes, which its message states beside) grows from two blocks to four by
    no more than what the forward saves (each block's input, as its rematerialization keeps it: the residual
    stream and any state a block passes the next, `saved_residuals`) and the added blocks' gradients in the
    dtype the update reads them, which it holds until the update runs, both read from the programs' own trees
    (`step_bytes`). Each reverse mode that forms a parameter gradient returns its input's cotangent only with
    it formed (`derivatives.with_gradients_formed`, or its dual for a transposed tangent rule), so XLA puts no
    block's cotangents off past their layer (rows 6027, 6173, 6471); a mixer or a block's parameter whose
    reverse mode holds more fails here, its temporaries', arguments' and outputs' growth stated beside. A
    decoder's layer boundary binds each layer's weight reduce-scatters one layer behind its backward (row
    15471), the layer above's unreduced gradients in flight while it runs: two blocks hold that layer of them
    at no depth they reach, four at every depth past the first two, so their growth allows one layer's
    unreduced weight gradients whole (`step_bytes`' `unreduced`), which deeper decoders add no more of
    (`grows_by_depth`). Every interior layer's weight all-gathers and gradient reduce-scatters run beside a
    launch of the step (`interior_collectives`, row 15471)."""
    two, four = (step_bytes(kind, layers, feature, copies) for layers in (2, 4))
    grown = {key: four[key] - two[key] for key in two}
    assert grown["live"] <= grown["saved"] + grown["gradients"] + four["unreduced"], f"{grown}"
    assert four["interior"] and not four["exposed"], f"{four}"


def grows_by_depth(kind: str, feature: str, copies: bool) -> None:
    """`holds` past its in-flight layer (row 15471): from four blocks to six, what a device's buffers hold at
    the step's peak grows by no more than what the forward saves and the added blocks' gradients, no
    allowance beside, the reduce-scatters a layer behind holding one layer of unreduced gradients at any
    depth."""
    four, six = (step_bytes(kind, layers, feature, copies) for layers in (4, 6))
    grown = {key: six[key] - four[key] for key in four}
    assert grown["live"] <= grown["saved"] + grown["gradients"], f"{grown}"
