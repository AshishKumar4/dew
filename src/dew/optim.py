"""The optimizer a recipe builds from an OptimConfig.

Every recipe builds the same solver: the config's learning-rate schedule
when it names one, weight decay passed in the optimizer's own keyword
arguments, and global-norm clipping. That is library behavior, so the
pieces are here and the recipes call them. The Trainer pools and normalizes
the gradient over the whole accumulation window before it calls this solver.

The 'muon' entry uses the production parameter-group split that the labs
converged on (docs/research/frontier-training.md). AdamW updates the
embeddings, the head, the router and the norms, and Muon updates the
matrices.

`optax.contrib.muon` combines the two optimizers, applying each to its own
group of parameters. Dew supplies the parameter spec, which says which group
a parameter belongs to and which of its axes form the matrix.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import functools
import glob
import inspect
import itertools
import json
import math
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tyro

from dew._moments import bf16_moments, int8_moments, scale_by_adam
from dew._records import share
from dew._schedule_pieces import (
    Horizon,
    anneal,
    cosine,
    joined,
    linear_schedule,
    ordered,
    power_law,
    power_schedule,
    ramp,
)
from dew.gauss_newton import gauss_newton, solved_directions
from dew.held_updates import holds_state, input_taken, refuse_untold, update_applied
from dew.laprop import laprop
from dew.mesh import LogicalAxes
from dew.newton_schulz import (
    NEWTON_SCHULZ,
    Preconditioning,
    as_matrices,
    dot_algorithm,
    fans,
    headed,
    muon_leaf,
    newton_schulz_flops,
    orthogonalized,
    polar_express,
)
from dew.nn.inspection import QK
from dew.nn.precision import at_least_fp32
from dew.nn.sharding import boxed, declared_axes, layer_norms, layers_of, parameter_path
from dew.optim_schedules import (
    Peaked,
    Rates,
    ScheduleBase,
    group_named,
    placed_like,
    rates_of,
    scheduled_solver,
)
from dew.registry import Aliases, JsonDict, optimizers, record_argument, schedules

# Attention stores its projections either as one matrix over the flattened
# head space or as a dimension per head. The head dimensions count as one
# side of the matrix, so both layouts get the same orthogonalized update.
HEAD_AXES = frozenset({'heads', 'head_dim', 'kv'})

# An expert dimension stacks whole matrices, one per expert, so it is a batch
# axis, as a block-diagonal kernel's group dimension is ('groups', DeepSeek
# V4's grouped output projection). Each names neither side, and optax
# orthogonalizes each expert or group on its own (optax/contrib/_muon.py:56-74).
# No rule shards 'groups', so a group stack stays whole on every device.
BATCH_AXES = frozenset({'exp', 'groups'})

# A parameter that maps into or out of a discrete index is a lookup, so AdamW
# keeps the embeddings, the head and the router
# (docs/research/frontier-training.md:257). An expert dimension is one of
# these when it is the output, counting the experts a router scores, and a
# batch axis when it leads, stacking one matrix per expert.
SELECTION_AXES = frozenset({'vocab', 'output'})


def _matrix_sides(axes: LogicalAxes) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Split a declared parameter's axes into a contracted and an output side, None where they are
    not two.

    A dimension continues the side before it when the declaration leaves it
    unnamed, as the spatial dimensions of a patch embedding are. It also
    continues that side when it and its predecessor are both head
    dimensions. What is left has to be two sides, one contracted and one
    output, as MaxText's per-name table produces for its own trees
    (maxtext utils/muon_utils.py:100-175).
    """
    sides: list[list[int]] = []
    for dimension, name in enumerate(axes):
        if name in BATCH_AXES:
            continue
        previous = axes[dimension - 1] if dimension else None
        continues = bool(sides) and (
            name is None or (name in HEAD_AXES and previous in HEAD_AXES))
        if continues:
            sides[-1].append(dimension)
        else:
            sides.append([dimension])
    if len(sides) != 2:
        return None
    return tuple(sides[0]), tuple(sides[1])


FRESH_LEARNING_RATE = 2e-4
"""The peak rate a module drawn fresh beside a loaded base trains at where a run names no groups
(`OptimConfig.fresh_groups`), on the run's own schedule's shape: a base fine-tunes at a rate a fresh
module barely moves at. On a context-only task over a loaded Qwen3.5 slice held frozen, an IDEFICS block
at a base rate of 5e-6 learned on every seed from 5e-5 to 5e-4 under AdamW with decay and from 5e-5 to
5e-3 under the Muon hybrid; at 5e-6 the Muon hybrid learned nothing, and at 1e-3 one AdamW seed in three
did not learn (ledger 2419). This is the middle of the rates both held on every seed."""


def weight_decay_mask(params):
    """Mark every parameter but the biases and the vectors, which weight decay spares by default:
    nanoGPT's split (model.py, `GPT.configure_optimizers`), with Megatron Core's and timm's `bias`
    of any rank (core/optimizer/__init__.py, optim/_param_groups.py), a per-head one included. A
    stage-local run's leaf is read as a layer of it (`layers_of`)."""
    def decays(path: jax.tree_util.KeyPath, param) -> bool:
        return param.ndim - layers_of(path)[1] >= 2 and parameter_path(path)[-1:] != ("bias",)
    return jax.tree_util.tree_map_with_path(decays, params)


def _shifted(numbers: optax.contrib.MuonDimensionNumbers, stacked: int) -> optax.contrib.MuonDimensionNumbers:
    """`numbers` of a layer's leaf on a leaf that stacks layers over its `stacked` leading dimensions,
    which Muon reads as batch axes and orthogonalizes each matrix of on its own."""
    def moved(axes):
        return tuple(axis + stacked for axis in axes) if isinstance(axes, Sequence) else axes + stacked
    return optax.contrib.MuonDimensionNumbers(moved(numbers.reduction_axis), moved(numbers.output_axis))


def muon_partition(params) -> dict[str, str]:
    """Where Muon's parameter split sends each parameter (`muon_weight_dimension_numbers`), by its path
    (`jax.tree_util.keystr`): 'muon', or 'adamw' and why, the record a run keeps of the split.

    AdamW takes a parameter of rank below two, a bias, and a parameter that
    maps into or out of a discrete index: the vocabulary, the model's output
    space, or the expert a router picks. That is the split four labs
    cross-confirmed. It takes too a per-channel filter, rank 3 with an input
    dimension of 1 (a depthwise convolution's `[channels, 1, taps]`, Gated
    DeltaNet's conv1d), a vector a channel. Everything else is a matrix, its
    stacked axes (an expert's) batched and its head axes one side, and goes to
    Muon through optax's dimension numbers; a parameter that is none of these,
    declared axes that are not one contracted and one output side or an
    undeclared tensor of rank above two, is refused, as which of its axes form
    the matrix is what the split cannot guess.

    Which group a parameter lands in is read off the logical axes its module
    declares (`dew.nn.sharding`), the same table the sharding derivation
    reads, so one declaration answers both questions. An undeclared matrix of
    rank two, or one declared with no axis named (replicated, as Gemma 3n's
    AltUp matrices are), takes Linen's kernel convention, contracting axis 0
    into axis 1.
    """
    return {jax.tree_util.keystr(path): reason
            for path, (_, reason) in _placements(params).items()}


def muon_weight_dimension_numbers(params):
    """Build a `MuonDimensionNumbers` per parameter, None where AdamW steps in (`muon_partition`).

    Optax reads one spec tree shaped like the parameters and treats a None
    leaf as an AdamW parameter (optax/contrib/_muon.py:660-675).
    """
    placed = _placements(params)
    return jax.tree_util.tree_map_with_path(lambda path, _: placed[path][0], params)


def declaring(optimizer: optax.GradientTransformation,
              table: Callable[[], Mapping[tuple[str, ...], LogicalAxes]]) -> optax.GradientTransformation:
    """`optimizer` reading its parameters' logical axes from `table()` (`dew.nn.sharding.boxed`) wherever
    its init and update are traced: Muon finds each matrix's sides in its update too, which optax resolves
    from the updates it is handed (optax/contrib/_muon.py, `update_fn`), and a step, a plan's footprint
    and a lowering ahead each trace it apart. `table` is read at each trace, so a trainer hands the axes
    its objective's init boxes once it has traced them (`Trainer._boxed_axes`). A caller of Dew's
    optimizers outside a trainer gives its unboxed parameters and gradients the same way, under
    `boxed(boxed_axes(variables))`."""
    def init(params):
        with boxed(table()):
            return optimizer.init(params)

    def update(updates, state, params=None, **extra):
        with boxed(table()):
            return optimizer.update(updates, state, params, **extra)

    if isinstance(optimizer, optax.GradientTransformationExtraArgs):
        return optax.GradientTransformationExtraArgs(init, update)
    return optax.GradientTransformation(init, update)


def _placements(params) -> dict[jax.tree_util.KeyPath, tuple[optax.contrib.MuonDimensionNumbers | None, str]]:
    """Each parameter's Muon dimension numbers, None for AdamW, and the reason (`muon_partition`), by its
    path. A matrix's declared sides are read first, so a projection of one head, `[embed, 1, head_dim]`,
    is the matrix its declaration names; only a parameter no declaration makes a matrix is read as a
    per-channel filter by its shape."""
    leaves = jax.tree_util.tree_leaves_with_path(params)
    decaying = jax.tree_util.tree_leaves(weight_decay_mask(params))
    placed = {}
    for (path, param), decays in zip(leaves, decaying, strict=True):
        placed[path] = _placement(path, param, decays)
    return placed


def _placement(path: jax.tree_util.KeyPath, param,
               decays: bool) -> tuple[optax.contrib.MuonDimensionNumbers | None, str]:
    """A parameter's Muon dimension numbers or None for AdamW, and why; a stage-local run's leaf read as
    each of its stored layers, its stacked leading dimensions Muon's batch axes (`layers_of`)."""
    if not decays:
        return None, "adamw: a bias or of rank below two"
    stacked = layers_of(path)[1]
    rank = param.ndim - stacked
    declared_all = declared_axes(path, param.ndim)
    axes = None if declared_all is None else declared_all[stacked:]
    # A declaration that names no axis says how the parameter shards (whole, on every device),
    # not which of its axes form the matrix, so it reads as an undeclared one (AltUp's).
    named = None if axes is None or all(axis is None for axis in axes) else axes
    if named is not None:
        if SELECTION_AXES & {axis for axis in named if axis is not None} or named[-1] in BATCH_AXES:
            return None, "adamw: a lookup into or out of a discrete index"
        sides = _matrix_sides(named)
        if sides is not None:
            return _shifted(optax.contrib.MuonDimensionNumbers(*sides), stacked), "muon"
        # Its stacking axes set aside (`BATCH_AXES`: a group stack), two dimensions declared on one side
        # (('groups', 'attention', None), DeepSeek V4's grouped output projection) are each stacked
        # matrix as its two dimensions make it, as an undeclared one is: contracted into the output side.
        matrix = [dimension for dimension, name in enumerate(named) if name not in BATCH_AXES]
        if len(matrix) == 2 and len(matrix) < len(named):
            return _shifted(optax.contrib.MuonDimensionNumbers((matrix[0],), (matrix[1],)), stacked), "muon"
    if rank == 3 and param.shape[stacked + 1] == 1:
        return None, "adamw: a per-channel filter, [channels, 1, taps], a vector a channel"
    # A matrix whose declaration names one side (`('embed', None)`, a projection the rules shard on one
    # side and leave whole on the other) is the matrix its rank makes it, as an undeclared one is: two
    # dimensions are one contracted side and one output side whatever the declaration names.
    if named is not None and rank > 2:
        raise ValueError(
            f"{jax.tree_util.keystr(path)} is declared {named}, which is not one contracted side and one "
            "output side, so Muon cannot tell what its matrix is. An axis that stacks matrices rather "
            "than being part of one belongs in BATCH_AXES.")
    if rank > 2:
        raise ValueError(
            f"{jax.tree_util.keystr(path)} has rank {rank} and no declared logical axes, so Muon "
            "cannot tell which of its axes form the matrix. Declare its axes where its module draws it "
            "(nn.with_logical_partitioning, dew.nn.sharding.declared).")
    return _shifted(optax.contrib.MuonDimensionNumbers(), stacked), "muon"


def _muon_groups(learning_rate, weight_decay=0.0, adam_weight_decay=None, *, ns_coeffs=NEWTON_SCHULZ,
                 ns_steps: int = 5, beta: float = 0.95, eps: float = 1e-8, weight_decay_mask=None,
                 mu_dtype=None, nu_dtype=None, nesterov: bool = True, adaptive: bool = False,
                 preconditioning: Preconditioning = "frobenius", consistent_rms: float | None = None,
                 ns_precision: jax.lax.DotAlgorithmPreset | str | None = None,
                 per_head: Mapping[str, int] | None = None, neuron_beta2: float | None = None,
                 adam_b1: float = 0.9, adam_b2: float = 0.999, adam_eps_root: float = 0.0,
                 adam_learning_rate=None, ns_group: int | None = None) -> optax.GradientTransformation:
    """Run Muon over the matrices and AdamW over the rest, on one schedule. The AdamW group decays
    its norms and biases too, at `adam_weight_decay` or else `weight_decay`: Moonlight shares the
    decay among matrix and non-matrix parameters, RMSNorm's included (arXiv 2502.16982, 2.2).

    optax.contrib.muon's composition, its arguments and state alike: the parameters partitioned into
    the two groups (`muon_weight_dimension_numbers`), Muon's momentum, optax's shape scaling, which
    optax 0.2.8 does not export (`_scale_by_shape`), the decay and the rate, its Newton-Schulz optax's
    own in the run's numerics, or at `ns_precision`, a dot algorithm a record holds by its name, over whole
    matrices spread across the devices (`scale_by_muon`). Opt-in beside it: `per_head`, the parameters
    whose output side is a stack of heads, by pattern (`parameter_name`), and each head's width, each
    head's block orthogonalized and scaled alone (Kimi K3's per-head Muon, arXiv 2607.24653 2.5);
    `ns_coeffs="polar_express"`, Polar Express's coefficients (`polar_express`); and `neuron_beta2`,
    NorMuon's neuron-wise normalization of the orthogonal update at that second-moment decay
    (`scale_by_neuron_norm`).

    Its Newton-Schulz runs once an update, whatever its microbatches: a Qwen3.5-4B decision fine-tune on
    one H100 takes each accumulating microbatch of 8192 tokens about as AdamW does (471 ms against 469)
    and its update's in 860 ms against AdamW's 516 (the bfloat16 iteration), so an update of eight
    microbatches, 65,536 tokens, takes about 4156 ms against 3797, 9.4% over AdamW, and one of 32,
    262,144 tokens, 15,529 against 15,145, 2.5%; at 8192 tokens, one microbatch an update, 844 ms against
    495 (1.71x), the iteration undivided (node jobs LR-h100-muon-2752c at 699d038ca and
    LR-h100-muon-262144 at 8ac4afe5d; `ns_operands` holds each precision's; ledger 2637, 2685, 2752). A
    state partitioned over devices (FSDP) is untimed."""
    def labels(params):
        return jax.tree.map(lambda numbers: "adam" if numbers is None else "muon",
                            muon_weight_dimension_numbers(params), is_leaf=muon_leaf)
    muon = optax.chain(
        scale_by_muon(ns_coeffs, ns_steps, beta, eps, mu_dtype, nesterov=nesterov, adaptive=adaptive,
                      preconditioning=preconditioning, ns_precision=ns_precision, per_head=per_head,
                      ns_group=ns_group),
        *(() if neuron_beta2 is None else (scale_by_neuron_norm(neuron_beta2, per_head=per_head),)),
        _scale_by_shape(consistent_rms, per_head),
        optax.add_decayed_weights(weight_decay, weight_decay_mask),
        optax.scale_by_learning_rate(learning_rate))
    # Dew's AdamW, its moments' arithmetic and storage the AdamW run's own (`scale_by_adam`): `nu_dtype` as
    # `mu_dtype`, and its decay of every leaf of the group, norms and biases included (no mask).
    adam = _adamw(learning_rate if adam_learning_rate is None else adam_learning_rate, b1=adam_b1, b2=adam_b2,
                  eps=eps, eps_root=adam_eps_root, mu_dtype=mu_dtype, nu_dtype=nu_dtype, nesterov=nesterov,
                  weight_decay=weight_decay if adam_weight_decay is None else adam_weight_decay)
    return optax.partition({"muon": muon, "adam": adam}, labels)


def scale_by_muon(ns_coeffs=NEWTON_SCHULZ, ns_steps: int = 5, beta: float = 0.95, eps: float = 1e-8,
                  mu_dtype=None, *, nesterov: bool = True, adaptive: bool = False,
                  preconditioning: Preconditioning = "frobenius",
                  ns_precision: jax.lax.DotAlgorithmPreset | str | None = None,
                  per_head: Mapping[str, int] | None = None, ns_group: int | None = None
                  ) -> optax.GradientTransformation:
    """optax.contrib.scale_by_muon, its momentum, Nesterov step, bias correction and state (`MuonState`) as
    optax's, its coefficients `ns_coeffs` as optax's Muon reads them (a preset's name too,
    `_coefficients`), and each matrix's Newton-Schulz optax's own in the run's numerics, or at
    `ns_precision`'s dot algorithm (`ns_operands`), run whole on one device, the matrices spread across the
    devices (`orthogonalized`), the stacks of one shape joined `ns_group` at a time, all where None
    (`spread_stacks`): the fewer joined, the more products and the less their copies hold, which a run states
    (`OptimConfig`'s `ns_group`), else its plan, all joined unless the step fits only one at a time
    (`dew.newton_schulz.released`, row 5889). Each parameter's matrix is its dimension
    numbers' (`muon_weight_dimension_numbers`), or each of its heads' where `per_head` names it
    (`head_widths`)."""
    coefficients = _coefficients(ns_coeffs, ns_steps)
    algorithm = dot_algorithm(ns_precision)

    def init_fn(params):
        return optax.contrib.MuonState(count=jnp.zeros([], jnp.int32), ns_coeffs=coefficients,
                                       mu=optax.tree.zeros_like(params, dtype=mu_dtype))

    def update_fn(updates, state, params=None):
        del params
        mu = optax.tree.update_moment(updates, state.mu, beta, 1)
        count = optax.safe_increment(state.count)
        if nesterov:
            mu_hat = jax.tree.map(lambda moment, update: beta * moment + (1 - beta) * update,
                                  optax.tree.bias_correction(mu, beta, optax.safe_increment(count)),
                                  optax.tree.bias_correction(updates, beta, count))
        else:
            mu_hat = optax.tree.bias_correction(mu, beta, count)
        # The coefficients the transform was built with, constants of its program (`newton_schulz`), where
        # its state's are read at run time; the state holds them too, as optax's does.
        orthogonal = orthogonalized(mu_hat, muon_weight_dimension_numbers(mu_hat), coefficients, ns_steps,
                                    eps, preconditioning, algorithm, head_widths(mu_hat, per_head),
                                    group=ns_group)
        if adaptive:
            # The orthogonal update scaled by the dual norm of the momentum's (arXiv 2409.20325), each
            # stored layer's its own, summed over its own axes alone (`layers_of`).
            def dual(path, moment, update):
                axes = tuple(range(layers_of(path)[1], update.ndim))
                return jnp.sum(moment.conj() * update, axis=axes, keepdims=True) * update
            orthogonal = jax.tree_util.tree_map_with_path(dual, mu_hat, orthogonal)
        return orthogonal, optax.contrib.MuonState(count, optax.tree.cast(mu, mu_dtype), state.ns_coeffs)
    return optax.GradientTransformation(init_fn, update_fn)


def _coefficients(ns_coeffs, ns_steps: int) -> jax.Array:
    """The Newton-Schulz coefficients optax's Muon iterates by for `ns_coeffs`, a preset's name (`"dion"`,
    or Dew's `"polar_express"`, `polar_express`) or one triple or a schedule of them, as the state optax's
    public Muon builds holds them: its last `ns_steps` triples of a schedule, a preset's by its name."""
    if isinstance(ns_coeffs, str) and ns_coeffs == "polar_express":
        ns_coeffs = polar_express(ns_steps)
    built = optax.contrib.muon(0.0, ns_coeffs=ns_coeffs, ns_steps=ns_steps)
    state = built.init({"matrix": jnp.zeros((1, 1))})
    found = [leaf for leaf in jax.tree.leaves(state, is_leaf=lambda node: isinstance(
        node, optax.contrib.MuonState)) if isinstance(leaf, optax.contrib.MuonState)]
    return jnp.asarray(found[0].ns_coeffs)


def _scale_by_shape(consistent_rms: float | None, per_head: Mapping[str, int] | None = None
                    ) -> optax.GradientTransformation:
    """optax.contrib's shape scaling of Muon's update (`scale_by_shape`'s, by its own scalings, which optax
    0.2.8 does not export; ported from its optax/contrib/_muon.py at commit
    107e9ad20ca62bcbee1a8c016daab71c690a678c, Copyright 2025 DeepMind Technologies Limited, Apache License
    2.0, licenses/optax-LICENSE; deleted once optax exports them or its public Muon takes an orthogonalizer
    of its own), each
    matrix's fans its dimension numbers' (`fans`), a head's matrix's its own where `per_head` names its width
    (`head_widths`): Jordan's width transfer, `sqrt(max(1, out / in))`, or Moonlight's consistent RMS where
    `consistent_rms` is given, `sqrt(max(in, out)) * consistent_rms`."""
    def by_shape(update, numbers):
        fan_in, fan_out = fans(update, numbers)
        if consistent_rms is None:
            return jnp.sqrt(jnp.maximum(1, fan_out / fan_in)) * update
        return jnp.sqrt(jnp.maximum(fan_in, fan_out)) * consistent_rms * update

    def scaled(update, numbers, width):
        if width is None:
            return by_shape(update, numbers)
        # A head's matrix is its stack's `[batch, reduction, width]` (`headed`), scaled by its own fans.
        stack, back = as_matrices(update, numbers)
        heads, apart = headed(stack, width)
        each = optax.contrib.MuonDimensionNumbers(reduction_axis=1, output_axis=2)
        return back(apart(by_shape(heads, each)))

    def update_fn(updates, state, params=None):
        del params
        numbers = muon_weight_dimension_numbers(updates)
        widths = jax.tree.leaves(head_widths(updates, per_head), is_leaf=lambda node: node is None)
        leaves, structure = jax.tree.flatten(updates)
        scaled_leaves = [scaled(leaf, shape, width) for leaf, shape, width in zip(
            leaves, jax.tree.leaves(numbers, is_leaf=muon_leaf), widths, strict=True)]
        return jax.tree.unflatten(structure, scaled_leaves), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update_fn)


def muon_update_flops(params, steps: int, per_head: Mapping[str, int] | None = None) -> float:
    """Muon's Newton-Schulz FLOPs an update over `params` (`newton_schulz_flops`): each parameter it takes
    (`muon_weight_dimension_numbers`) as the stack of matrices it orthogonalizes, a head's alone where
    `per_head` names its width (`head_widths`), at `steps` iterations."""
    numbers = jax.tree.leaves(muon_weight_dimension_numbers(params), is_leaf=muon_leaf)
    widths = jax.tree.leaves(head_widths(params, per_head), is_leaf=lambda node: node is None)
    stacks = [jax.eval_shape(lambda held, shape=shape, width=width: headed(as_matrices(held, shape)[0],
                                                                         width)[0], leaf)
              for leaf, shape, width in zip(jax.tree.leaves(params), numbers, widths, strict=True)
              if shape is not None]
    return sum(newton_schulz_flops(matrices, rows, columns, steps)
               for matrices, rows, columns in (stack.shape for stack in stacks))


def head_widths(updates, per_head: Mapping[str, int] | None):
    """Each update's head width where `per_head` names its parameter by a pattern (`parameter_name`), the
    first that matches, else None: a tree of the updates' shape. A stage-local run's leaf takes its stored
    layers' width, which they must agree on (`layers_of`)."""
    def named(path: jax.tree_util.KeyPath) -> int | None:
        name = parameter_name(path)
        return next((given for pattern, given in (per_head or {}).items()
                     if fnmatch.fnmatchcase(name, pattern)), None)

    def width(path: jax.tree_util.KeyPath, _) -> int | None:
        widths = {named(layer) for layer in layers_of(path)[0]}
        if len(widths) > 1:
            raise ValueError(
                f"the layers {jax.tree_util.keystr(path)} stacks by stage take unlike head widths "
                f"({sorted(widths, key=str)}); give a stacked run's layers one width, or keep every layer "
                "whole on every stage (Layout(stage_local=False))")
        return widths.pop()
    return jax.tree_util.tree_map_with_path(width, updates)


def scale_by_neuron_norm(beta2: float = 0.95, eps: float = 1e-10, per_head: Mapping[str, int] | None = None
                         ) -> optax.GradientTransformation:
    """NorMuon's neuron-wise normalization of an orthogonal update (arXiv 2510.05491, Algorithm 1 lines
    7-9, its code's `normuon_update`): each output neuron's second moment, the mean square of its row of
    the update over the reduction side, decayed at `beta2`; the update divided by its root plus `eps`; and
    each matrix (a head's, where `per_head` names it) scaled back to the orthogonal update's own Frobenius
    norm, as its code keeps it, so the shape scaling after it (`_scale_by_shape`) sets its size: Jordan's
    as its code, or Moonlight's consistent RMS of 0.2 as its paper's `0.2 sqrt(mn) / ||O||_F`."""
    def stacks(tree) -> list[tuple[jax.Array, Callable[[jax.Array], jax.Array]]]:
        # Each leaf's matrices by its own declared dimension numbers, read over the whole tree.
        return [as_matrices(leaf, numbers) for leaf, numbers in zip(
            jax.tree.leaves(tree), jax.tree.leaves(muon_weight_dimension_numbers(tree), is_leaf=muon_leaf),
            strict=True)]

    def init_fn(params):
        # Each leaf's moment a row a matrix, its stage-local layers' stacking dimensions kept ahead of them
        # (`layers_of`), so the stage boundary converts it as the parameter it mirrors.
        def moment(path: jax.tree_util.KeyPath, leaf: jax.Array, matrices: jax.Array) -> jax.Array:
            layers = leaf.shape[:layers_of(path)[1]]
            return jnp.zeros((*layers, matrices.shape[0] // math.prod(layers), matrices.shape[2]),
                             jnp.float32)
        held = jax.tree_util.tree_flatten_with_path(params)[0]
        return jax.tree.unflatten(jax.tree.structure(params), [
            moment(path, leaf, matrices)
            for (path, leaf), (matrices, _) in zip(held, stacks(params), strict=True)])

    def update_fn(updates, state, params=None):
        del params
        widths = jax.tree.leaves(head_widths(updates, per_head), is_leaf=lambda node: node is None)
        structure = jax.tree.structure(updates)
        moments = jax.tree.leaves(state)
        normed, kept = [], []
        for (matrices, back), moment, width in zip(stacks(updates), moments, widths, strict=True):
            # In float32 at least, so a neuron's guard and a block's squared sums hold in a half dtype.
            working = matrices.astype(jnp.promote_types(matrices.dtype, jnp.float32))
            flat = moment.reshape(matrices.shape[0], matrices.shape[2])
            # Each entry's squared magnitude, `z conj(z)`'s real part (`|z|^2`) of a complex one, whose
            # `square` (`z^2`) would turn its imaginary part onto the real axis; a real one's own square.
            neuron = beta2 * flat + (1 - beta2) * jnp.mean(jnp.real(working * jnp.conj(working)), axis=1)
            divided = working / (jnp.sqrt(neuron)[:, None, :] + eps)
            blocks, blocked = headed(working, width), headed(divided, width)
            norm = (jnp.linalg.norm(blocks[0], axis=(1, 2), keepdims=True)
                    / (jnp.linalg.norm(blocked[0], axis=(1, 2), keepdims=True) + eps))
            normed.append(back(blocked[1](blocked[0] * norm)).astype(matrices.dtype))
            kept.append(neuron.astype(jnp.float32).reshape(moment.shape))
        return jax.tree.unflatten(structure, normed), jax.tree.unflatten(jax.tree.structure(state), kept)
    return optax.GradientTransformation(init_fn, update_fn)


QK_PROJECTIONS = frozenset({'q_proj', 'q_b_proj', 'k_proj', 'kv_b_proj'})
"""The projection names the clip rescales: the query and key projections of
grouped-query attention and, for latent attention, the per-head output
projections. Anything else keeps its update untouched."""


def _dict_names(path: jax.tree_util.KeyPath) -> tuple[str, ...]:
    """List the dict keys along `path`, dropping the sequence indices a stacked
    view never produces on a parameter tree."""
    return tuple(entry.key for entry in path
                 if isinstance(entry, jax.tree_util.DictKey))


def parameter_name(path: jax.tree_util.KeyPath) -> str:
    """A parameter's path under `params` as a pattern matches it: its dict keys joined by '/'
    (`layers_0/attn/q_proj/kernel`), as a `ParamGroup`'s and an inspection's patterns read it."""
    return "/".join(_dict_names(path))


def _sown(node, name: str):
    """Read the array a sowed collection holds under `name`: the elementwise largest of its calls'. A layer
    called more than once (a looped layer, once a pass, `dew.batch.sown_calls`) sows once a call, each over
    the same weights, so the clip bounds them by the largest logit any call reads; its geometry is every
    call's alike."""
    value = node.get(name) if isinstance(node, Mapping) else None
    if value is None:
        return None
    return functools.reduce(jnp.maximum, value) if isinstance(value, (tuple, list)) else value


def _clip_scale(s_max: jax.Array, tau: float, guard: float) -> jax.Array:
    """Compute each head's rescale: `min(1, tau / (s + guard))` past `tau`, else 1.0.

    The `guard` is each implementation's own: MaxText's latent clip reads
    `minimum(1, tau / (s + 1e-6))`, and Megatron Core's grouped `clip_qk`
    reads `min(1, tau / s)` (guard 0). A head whose every logit is
    non-positive clips nothing on either path: there MaxText's formula goes
    negative and would flip the weights' sign, and Megatron's square root of
    it is NaN, so Dew holds those heads at 1.0."""
    return jnp.where(s_max > 0, jnp.minimum(1.0, tau / (s_max + guard)), 1.0)


def _columns(gamma: jax.Array, split: int, last: int, dtype) -> jax.Array:
    """`gamma` over `split` heads of a leaf's last axis, `last` wide, as one factor a column: the
    `[last]` vector a step's rescale holds, the same shape however the clip groups the heads, at
    `dtype` (float32 or wider, the leaf's: `at_least_fp32`)."""
    return jnp.broadcast_to(jnp.asarray(gamma, dtype).reshape(split, -1),
                            (split, last // split)).reshape(last)


def _rescaled(stepped: jax.Array, columns: jax.Array) -> jax.Array:
    """`stepped`, a leaf after its step, rescaled by its float32 `columns` factors along its last axis:
    the product formed at float32 or wider and rounded to the leaf's dtype once, the paper's
    `gamma * (W + update)` (Megatron Core's `clip_qk`, MaxText's `_clip_mla_weight`). A stage-local
    run's leaf takes its layers' columns stacked ahead of the last axis, each layer's on its own row."""
    columns = columns.reshape((*columns.shape[:-1], *(1,) * (stepped.ndim - columns.ndim), columns.shape[-1]))
    return (stepped.astype(at_least_fp32(stepped.dtype)) * columns).astype(stepped.dtype)


def _mla_query_gamma(scale: jax.Array, nope: jax.Array, width: int) -> jax.Array:
    """Build the per-head rescale for a latent query projection.

    Returns `[heads, width]`. The no-positional-embedding slice takes
    `sqrt(scale)`, because query and key each carry half the clip; the rotary
    slice takes the full `scale`, since no key rescales with it. `nope` stays
    a traced value, so only the shape is static."""
    is_nope = jnp.arange(width)[None, :] < nope
    return jnp.where(is_nope, jnp.sqrt(scale)[:, None], scale[:, None])


def _mla_key_gamma(scale: jax.Array, nope: jax.Array, width: int) -> jax.Array:
    """Build the per-head rescale for a latent key and value projection.

    Returns `[heads, width]`. The no-positional-embedding slice takes
    `sqrt(scale)`, half the clip; the value slice keeps 1.0, since no logit
    passes through it."""
    is_nope = jnp.arange(width)[None, :] < nope
    return jnp.where(is_nope, jnp.sqrt(scale)[:, None],
                     jnp.ones((), scale.dtype))


def _qk_normed(params) -> set[tuple[str, ...]]:
    """The layers whose parameters hold a query or key norm (`q_norm`,
    `k_norm`), read off the tree's paths, a stage-local run's as its stored
    layers (`layers_of`)."""
    layers = set()
    for path, _ in jax.tree_util.tree_leaves_with_path(params):
        for held in layers_of(path)[0]:
            names = _dict_names(held)
            if len(names) >= 2 and names[-2] in ('q_norm', 'k_norm'):
                layers.add(names[:-2])
    return layers


@dataclasses.dataclass(frozen=True)
class _ClipLayer:
    """What one query or key leaf's clip reads of its layer's sown collection (`_ClipLayer.of`): its
    projection's name, its heads' largest logits (`s_max`), the leaf's width and dtype at float32 or wider,
    and the latent no-positional width or the key-head count and head width its layer sowed."""

    names: tuple[str, ...]
    projection: str
    s_max: jax.Array
    last: int
    wide: Any
    nope: jax.Array | None
    kv_heads: jax.Array | None
    head_dim: jax.Array | None

    @property
    def heads(self) -> int:
        return self.s_max.shape[0]

    @staticmethod
    def of(qk_stats, normed: set[tuple[str, ...]], path: jax.tree_util.KeyPath, param) -> _ClipLayer:
        names = _dict_names(path)
        if names[:-2] in normed:
            raise ValueError(
                f"QK-Clip reaches {'.'.join(names)}, whose layer norms its queries and keys: the "
                "norm divides the kernels' scale back out of the logits, so the clip cannot bound "
                "them. Train this model with 'muon', or build it with qk_norm=False")
        node = qk_stats
        for name in names[:-2]:
            node = node.get(name) if isinstance(node, Mapping) else None
            if node is None:
                break
        logged = _sown(node, 'max_logits')
        if logged is None:
            raise ValueError(
                f"QK-Clip reaches {'.'.join(names)} but its layer sowed no max "
                f"logits; the model has to sow them under the {QK!r} collection "
                "for the clip to know what fires")
        # Float32 or wider, the leaf's: a float32 or bf16 run's clip is float32 as ever, and a float64
        # read of it computes it in float64.
        wide = at_least_fp32(param.dtype)
        logged = jnp.asarray(logged)
        s_max = jnp.max(logged.astype(jnp.promote_types(wide, at_least_fp32(logged.dtype))), axis=0)
        heads = s_max.shape[0]
        last = param.shape[-1]
        if last % heads:
            raise ValueError(
                f"QK-Clip cannot split {'.'.join(names)} of width {last} into "
                f"{heads} heads")
        return _ClipLayer(names, names[-2], s_max, last, wide, _sown(node, 'qk_nope'),
                          _sown(node, 'kv_heads'), _sown(node, 'head_dim'))

    @property
    def per_head(self) -> bool:
        """Whether the leaf rescales per head: a latent query or key projection (MaxText's clip), where
        every other rescales per query group (Megatron Core's)."""
        return self.projection == 'kv_b_proj' or (self.projection in ('q_proj', 'q_b_proj')
                                                  and self.nope is not None)

    @property
    def guard(self) -> float:
        """The rescale's guard (`_clip_scale`): MaxText's where the layer sowed a latent width, else none."""
        return 1e-6 if self.nope is not None else 0.0

    def grouped(self) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Each query head's group, h // (heads / kv_heads), the grouping the kernels repeat the keys over,
        with the key-head count and head width the layer sowed; `kv_heads` stays a traced value, so only
        the shapes are static. Refused where the layer sowed neither."""
        if self.kv_heads is None or self.head_dim is None:
            raise ValueError(
                f"QK-Clip reaches {'.'.join(self.names)} with no key-head count or head width "
                "sowed; a query or key projection needs its layer's 'kv_heads' and 'head_dim'")
        return jnp.arange(self.heads) // (self.heads // self.kv_heads), self.kv_heads, self.head_dim

    def latent(self) -> jax.Array:
        """The no-positional width a latent projection's layer sowed (`per_head`'s)."""
        if self.nope is None:
            raise ValueError(
                f"QK-Clip reaches {'.'.join(self.names)} with no nope width sowed; "
                "a latent key projection needs its layer's 'qk_nope'")
        return self.nope


def _leaf_maxima(layer: _ClipLayer) -> jax.Array:
    """The logit maxima a query or key leaf's rescale reads, one a column of its last axis: its head's
    largest where the leaf rescales per head or is a grouped query projection, its key head's group's
    largest for a grouped key projection. The rescale falls as its maximum rises (`_clip_scale`, each gamma
    of it, a group's least scale), so the rescale of the largest of several steps' maxima is the least of
    their rescales, bit for bit: the maxima of the microsteps an update held back pool by their largest
    (`pooled_update`)."""
    if layer.per_head or layer.projection in ('q_proj', 'q_b_proj'):
        return _columns(layer.s_max, layer.heads, layer.last, layer.s_max.dtype)
    groups, kv_heads, _ = layer.grouped()
    grouped = jax.ops.segment_max(layer.s_max, groups, num_segments=layer.heads)
    return grouped[jnp.arange(layer.last) // (layer.last // kv_heads)]


def _leaf_rescale(layer: _ClipLayer, maxima: jax.Array, tau) -> jax.Array:
    """QK-Clip's post-step rescale of one query or key leaf (`_rescales` picks them), a factor a
    column of its last axis (`_columns`), from the logit `maxima` its columns read (`_leaf_maxima`).

    The clip acts on the weights after the step, `gamma * (W + update)`, and the step applies it
    there (`stepped`): an update that would land on it, `(gamma - 1) * W + gamma * update`, rounds at
    `W`'s scale twice where the product rounds once (ledger 1659).

    A projection's kernel and its bias rescale together, column for column, so
    a biased projection's queries and keys scale as an unbiased one's do.
    Leaves outside `QK_PROJECTIONS` keep their update. A named leaf whose
    layer sowed no maxima raises naming the layer, since stepping it
    unclipped would train a different model than the maxima describe. So
    does one whose layer norms its queries or keys (`normed`): the norm
    divides any scale of the kernels back out, so no rescale of them moves
    the logits, which the norm's own scales bound instead.

    Queries and keys rescale per query group, as Megatron Core's
    `SelfAttention.clip_qk` does (attention.py at core_v0.19.2), multi-head
    attention being the group of one: the group's rescale is the smallest
    of its heads', tau over its largest logit, and its query heads and its
    key head each take the square root, so every logit of the group scales
    by it. The layer sows its key-head count (`kv_heads`) and head width
    (`head_dim`) beside the maxima. An output-gated projection's head is its
    query and then its gate, and the gate keeps its weights: it is no
    logit, and the paper rescales the query and key weights alone. Latent
    attention rescales per head instead, the rope slice of its query by the
    full gamma."""
    heads, last, wide = layer.heads, layer.last, layer.wide
    if layer.per_head:
        scale = _clip_scale(maxima.reshape(heads, -1)[:, 0], tau, layer.guard)
        gamma = (_mla_key_gamma if layer.projection == 'kv_b_proj' else _mla_query_gamma)(
            scale, layer.latent(), last // heads)
        return _columns(gamma, heads, last, wide)
    if layer.projection in ('q_proj', 'q_b_proj'):
        groups, _, head_dim = layer.grouped()
        largest = jax.ops.segment_max(maxima.reshape(heads, -1)[:, 0], groups, num_segments=heads)
        grouped = _clip_scale(largest, tau, layer.guard)
        query = jnp.arange(last // heads)[None, :] < head_dim
        gamma = jnp.where(query, jnp.sqrt(grouped[groups])[:, None], jnp.ones((), grouped.dtype))
        return _columns(gamma, heads, last, wide)
    return jnp.sqrt(_clip_scale(maxima, tau, layer.guard)).astype(wide)


class QKClipState(NamedTuple):
    """The rescale QK-Clip leaves for the stepped weights (`stepped`): the updates the clip has taken part in,
    `steps`, and each query and key leaf's factor a column of its last axis by its path, every factor one
    before the first update or where no maxima were sown, so the state keeps one structure; and the logit
    maxima its columns read (`_leaf_maxima`) of the microsteps an update held back so far (`pooled`,
    `pooled_update`; zero where none was), which the update that applies them takes with its own. A
    stage-local run's leaf holds one entry a stored layer, by the layer's path (`layers_of`), as an unstacked
    tree holds it."""

    steps: jax.Array
    rescales: Mapping[str, jax.Array]
    pooled: Mapping[str, jax.Array]


class BoundsState(NamedTuple):
    """The clamp a bounded param group leaves for the stepped weights (`stepped`, `_keep_within`): the
    updates the group has taken part in, `steps`, and each of its leaves' `[lower, upper]` in the
    leaf's dtype, by its path."""

    steps: jax.Array
    bounds: Mapping[str, jax.Array]


def clips_qk(opt_state) -> bool:
    """Whether an optimizer state holds a QK-Clip's (`QKClipState`), however the optimizer composes it:
    a run then asks its objective for the step's attention logit maxima (`dew.objectives.Step.qk_stats`)
    and hands them to the update."""
    return holds_state(opt_state, QKClipState)


def scale_by_qk_clip(tau: float = 100.0) -> optax.GradientTransformationExtraArgs:
    """Rescale the query and key projections of every head past `tau`.

    This is Kimi K2's MuonClip (arXiv 2507.20534), applied after the update,
    per query group under grouped-query attention as Megatron Core clips it.
    The update passes through unchanged and the rescale rides the state
    (`QKClipState`), which `stepped` applies to the weights the update moved:
    one rounding of `gamma * (W + update)`, the paper's.

    The per-head maxima arrive as `qk_stats`, the `qk` collection the model
    sowed, which a run asks its objective for when its optimizer's state
    holds this transform's (`clips_qk`) and forwards from the loss's `Aux`,
    refusing a step whose objective returns none. Called without them, as a
    loop of plain optax calls may, the transform steps aside.

    Inside a wrapper that holds its update back over several calls (`optax.MultiSteps`, which runs the
    clip at the window's last alone; `optax.apply_every`, which runs it every call and zeroes all updates
    but the window's last), the trainer's commit pools each call's maxima in the clip's state
    (`pooled_update`), so the update is clipped by the largest logits of every microstep it trained on."""
    if tau <= 0:
        raise ValueError(f"the clip threshold bounds positive logits, got {tau}")

    def init_fn(params) -> QKClipState:
        return QKClipState(jnp.zeros([], jnp.int32), _rescales(params, None, tau, None),
                           _unpooled(params))

    def update_fn(updates, state, params=None, qk_stats=None, **extra_args):
        del extra_args
        if params is None:
            return updates, state
        return updates, state._replace(steps=optax.safe_increment(state.steps),
                                       rescales=_rescales(params, qk_stats, tau, state.pooled))

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def pooled_update(update: Callable[[optax.OptState], tuple], opt_state, params, qk_stats) -> tuple:
    """`update(opt_state)`, a call of an optimizer that may hold its update back over several calls, with
    this call's attention logit maxima (`qk_stats`, over `params`) pooled in every QK-Clip state it holds,
    however the optimizer composes the clip: before it, each leaf the state holds (a clip a partition
    masks holds its group's alone) pools the largest of its maxima and this call's (`_leaf_maxima`), which
    the clip's update takes with its own; after it, the pool is emptied where the call applied an update
    (`held_updates.update_applied`), and is as it was before the call where the wrapper skipped its input
    (`held_updates.input_taken`: a microstep `optax.MultiSteps` rejects trains nothing, so its logits clip
    nothing). The one thing a step's commit calls for the clip: the update that applies is clipped by the
    maxima of every microstep it trained on, whether the wrapper runs the clip at the window's last call
    alone (`optax.MultiSteps`) or every call (`optax.apply_every`)."""
    def is_clip(node) -> bool:
        return isinstance(node, QKClipState)

    def fold(state):
        if not is_clip(state):
            return state
        normed = _qk_normed(params)
        maxima = {key: jnp.maximum(state.pooled[key],
                                   _leaf_maxima(_ClipLayer.of(qk_stats, normed, layer, param))
                                   ).astype(state.pooled[key].dtype)
                  for key, layer, param in _clipped(params) if key in state.pooled}
        return state._replace(pooled=maxima)

    updates, after = update(jax.tree.map(fold, opt_state, is_leaf=is_clip))
    applied, taken = update_applied(opt_state, after), input_taken(opt_state, after)

    def settled(before, state):
        if not is_clip(state):
            return state
        return state._replace(pooled={
            key: jnp.where(applied, jnp.zeros_like(held), jnp.where(taken, held, before.pooled[key]))
            for key, held in state.pooled.items()})

    return updates, jax.tree.map(settled, opt_state, after, is_leaf=is_clip)


def _clipped(params):
    """Each query and key leaf the clip rescales (`QK_PROJECTIONS`), by its key in the clip's state, its
    path and the leaf: a stage-local run's leaf once a stored layer, each clipped by its own layer's
    maxima (`layers_of`)."""
    for path, param in jax.tree_util.tree_leaves_with_path(params):
        names = _dict_names(path)
        if len(names) < 2 or names[-1] not in ('kernel', 'bias') or names[-2] not in QK_PROJECTIONS:
            continue
        for layer in layers_of(path)[0]:
            yield jax.tree_util.keystr(layer), layer, param


def _rescales(params, qk_stats, tau, pooled) -> dict[str, jax.Array]:
    """Each query and key leaf's factor a column by its key (`_leaf_rescale`), from the logit maxima its
    columns read, this call's and the `pooled` ones of the calls its update held back (`pooled_update`); every
    factor one where no maxima were sown, so the state has one structure from its first step to its
    last."""
    if qk_stats is None:
        return {key: jnp.ones(param.shape[-1], at_least_fp32(param.dtype))
                for key, _, param in _clipped(params)}
    normed = _qk_normed(params)
    held = {}
    for key, layer, param in _clipped(params):
        clip = _ClipLayer.of(qk_stats, normed, layer, param)
        held[key] = _leaf_rescale(clip, jnp.maximum(pooled[key], _leaf_maxima(clip)), tau)
    return held


def _unpooled(params) -> dict[str, jax.Array]:
    """No maxima pooled yet (`QKClipState.pooled`): zero a column of each query and key leaf, which clips
    nothing, as no maximum at or below zero does (`_clip_scale`), so a logit's largest taken with it rescales
    as itself, bit for bit, and the state stays finite, as every checkpointed state must."""
    return {key: jnp.zeros(param.shape[-1], at_least_fp32(param.dtype))
            for key, _, param in _clipped(params)}


POST_STEP = (QKClipState, BoundsState)
"""The optimizer states whose effect acts on the weights an update moved (`stepped`)."""


def post_step_order(optimizer: optax.GradientTransformation, params) -> tuple[tuple, ...]:
    """The paths of `optimizer`'s post-step effects' states (`POST_STEP`) in its state over `params` (arrays
    or shapes), in the order its chain declares them: read from the state its init builds, as it builds it,
    before any flattening (a step's argument, `optax.MultiSteps`' `lax.cond`) sorts a named chain's names.
    The order `stepped` acts in."""
    order: list[tuple] = []

    def init(held) -> None:
        order.extend(path for path, _ in _post_step_effects(optimizer.init(held)))

    jax.eval_shape(init, params)
    return tuple(order)


def stepped(params, updates, before, after, order: Sequence[tuple]):
    """`params` moved by `updates`, then each post-step effect of the update that took the optimizer's
    state from `before` to `after`, in the chain's `order` (`post_step_order`): QK-Clip's rescale
    (`QKClipState`), one rounding of `gamma * (W + update)`, and a bounded group's clamp (`BoundsState`),
    exact. The weights a step stores, and the only way to form them (the trainer's transaction,
    `power_profiles`' averages). An effect acts where its transform ran and the call applied an update
    (`held_updates.update_applied`): a group a mask left out, an update a wrapper deferred or rejected
    (`optax.MultiSteps`, `optax.apply_if_finite`, whose state comes back as it was), or a call whose update
    a wrapper zeroes while its transforms run (`optax.apply_every`, row 7262) leaves the weights as the
    update moved them."""
    moved = optax.apply_updates(params, updates)
    applied = update_applied(before, after)
    # Either state may hold a named chain sorted by name: effects pair by their paths, in the chain's order.
    previous, current = dict(_post_step_effects(before)), dict(_post_step_effects(after))
    pairs = [(previous[path], current[path]) for path in order]
    if not pairs:
        return moved
    paths, leaves = zip(*jax.tree_util.tree_leaves_with_path(moved), strict=True)
    held = dict(zip(map(jax.tree_util.keystr, paths), leaves, strict=True))
    # Each leaf's entries in the effects' states, by the stored layers it stands for (`layers_of`).
    entries = {}
    for path in paths:
        layers, stacked = layers_of(path)
        entries[jax.tree_util.keystr(path)] = ([jax.tree_util.keystr(layer) for layer in layers], stacked)
    for previous, current in pairs:
        taken = (current.steps != previous.steps) & applied
        acted = current.rescales if isinstance(current, QKClipState) else current.bounds
        lacking = acted.keys() - {entry for layers, _ in entries.values() for entry in layers}
        if lacking:
            raise ValueError(f"the optimizer's state acts on {sorted(lacking)} after a step, which the "
                             "stepped parameters lack: step the tree the optimizer was updated with")
        for path, (layers, stacked) in entries.items():
            if layers[0] not in acted:
                continue
            leaf, first = held[path], acted[layers[0]]
            # A stacked leaf's layers' entries, stacked as the leaf stacks its layers.
            operand = jnp.stack([acted[layer] for layer in layers]).reshape(
                (*leaf.shape[:stacked], *first.shape)) if stacked else first
            done = (_rescaled(leaf, operand) if isinstance(current, QKClipState) else _clamped(leaf, operand))
            held[path] = jnp.where(taken, done, leaf)
    return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(moved), list(held.values()))


def _post_step_effects(state, path: tuple = ()) -> list[tuple[tuple, QKClipState | BoundsState]]:
    """Each post-step effect's state (`POST_STEP`) in an optimizer's `state`, by its path, in the order the
    state holds them: a named chain's (a dict by name) as it holds its names, which JAX's flattening sorts."""
    if isinstance(state, POST_STEP):
        return [(path, state)]
    children = (state.items() if isinstance(state, dict) else
                enumerate(jax.tree_util.tree_leaves(state, is_leaf=lambda node: node is not state)))
    return [found for key, child in children if child is not state
            for found in _post_step_effects(child, (*path, key))]


def _clamped(leaf: jax.Array, bounds: jax.Array) -> jax.Array:
    """`leaf` clamped into its `[lower, upper]` `bounds`, a stacked leaf's layers' bounds stacked ahead."""
    bounds = bounds.reshape((*bounds.shape[:-1], *(1,) * (leaf.ndim - bounds.ndim + 1), 2))
    return jnp.clip(leaf, bounds[..., 0], bounds[..., 1])


def _muonclip_groups(learning_rate, qk_clip_threshold: float = 100.0, **opts) -> optax.GradientTransformation:
    """Chain `_muon_groups` with the QK-Clip that follows the update."""
    return optax.chain(
        _muon_groups(learning_rate, **opts),
        scale_by_qk_clip(qk_clip_threshold))


class M3State(NamedTuple):
    """`scale_by_m3`'s state: the updates made so far, the fast momentum `M1`, the second moment `V`, the slow
    momentum `M2`, the gradients of the chunk in progress summed, and `M2` orthogonalized as the chunk
    began, `O2`."""
    updates: jax.Array
    fast: optax.Updates
    second: optax.Updates
    slow: optax.Updates
    chunk: optax.Updates
    slow_direction: optax.Updates


class M3GivenState(M3State):
    """`scale_by_m3`'s state where its caller gave its matrices' dimension numbers, which may name a stored
    layer's axes or a stacked leaf's as written: a stage-local run keeps every layer whole on every stage
    where those numbers read across a stacked leaf's layers, as its update's dataflow says
    (`dew.training.stages.whole_reading`), where M3's own default reads each stored layer."""


def scale_by_m3(*, beta1: float, beta2: float, beta3: float, alpha: float, eps: float, frequency: int,
                ns_steps: int = 5, weight_dimension_numbers=None,
                ns_precision: jax.lax.DotAlgorithmPreset | str | None = None) -> optax.GradientTransformation:
    """Multi-scale Momentum Muon, M3 (Behrouz et al., Nested Learning, arXiv 2512.24695, Algorithm 1):
    the direction `(O1 + alpha O2) / sqrt(V + eps)`, which `optax.scale_by_learning_rate` steps by.

    Each update adds `beta1 g` to the fast momentum `M1` and `beta2 g**2` to the second moment `V`, the
    algorithm's sums, neither decaying, and orthogonalizes `M1` by `ns_steps` Newton-Schulz iterations,
    Muon's in the run's numerics or at `ns_precision`'s dot algorithm, each matrix whole on one device and
    the matrices spread over the mesh
    (`orthogonalized`), each leaf shaped by its `weight_dimension_numbers`, a tree or a function of the
    updates as Muon's are; a leaf with none is one matrix, its rows the reduction. Its state is
    kept in float32 at least (`at_least_fp32`), so a bfloat16 matrix's momenta and gradients sum without
    rounding to its width, and the directions come back in that dtype. Once every
    `frequency` updates the slow momentum `M2` adds `beta3` times the chunk's gradients and is
    orthogonalized, `O2`, which the next chunk's updates read: the first chunk's is zero. The algorithm's
    sum, over `i = (k-1) f .. k f`, and eq. 75's, over `i = t - C .. t`, each hold f + 1 gradients, the one
    at a chunk's boundary in two chunks; here each enters `M2` once, with its own chunk's. The paper states
    no values for its factors, so each is the caller's.
    """
    if frequency < 1:
        raise ValueError(f"M3 updates its slow momentum once every `frequency` updates, got {frequency}")

    def orthogonal(moment):
        numbers = (jax.tree.map(lambda _: None, moment) if weight_dimension_numbers is None
                   else weight_dimension_numbers(moment) if callable(weight_dimension_numbers)
                   else weight_dimension_numbers)
        # A leaf with none is one matrix a stored layer, its rows the reduction: MuonDimensionNumbers' own
        # default, past a stage-local run's stacking dimensions (`layers_of`), which batch its layers.
        held = jax.tree_util.tree_flatten_with_path(moment)[0]
        given = jax.tree.leaves(numbers, is_leaf=lambda node: node is None or muon_leaf(node))
        numbers = jax.tree.unflatten(jax.tree.structure(moment), [
            _shifted(optax.contrib.MuonDimensionNumbers(), layers_of(path)[1]) if shape is None else shape
            for (path, _), shape in zip(held, given, strict=True)])
        return orthogonalized(moment, numbers, NEWTON_SCHULZ, ns_steps, 1e-8,
                              algorithm=dot_algorithm(ns_precision))

    kind = M3State if weight_dimension_numbers is None else M3GivenState

    def init_fn(params) -> M3State:
        zeros = jax.tree.map(lambda param: jnp.zeros(param.shape, at_least_fp32(param.dtype)), params)
        return kind(jnp.zeros([], jnp.int32), zeros, zeros, zeros, zeros, zeros)

    def update_fn(updates, state, params=None):
        del params
        updates = jax.tree.map(lambda gradient, moment: gradient.astype(moment.dtype), updates, state.fast)
        count = jnp.asarray(optax.safe_increment(state.updates))
        fast = jax.tree.map(lambda moment, gradient: moment + beta1 * gradient, state.fast, updates)
        second = jax.tree.map(lambda moment, gradient: moment + beta2 * jnp.square(gradient), state.second,
                              updates)
        direction = jax.tree.map(lambda fast, slow, second: (fast + alpha * slow) / jnp.sqrt(second + eps),
                                 orthogonal(fast), state.slow_direction, second)
        chunk = jax.tree.map(jnp.add, state.chunk, updates)

        def closed(chunk):
            slow = jax.tree.map(lambda moment, summed: moment + beta3 * summed, state.slow, chunk)
            return slow, optax.tree.zeros_like(chunk), orthogonal(slow)

        # The slow momentum and its orthogonalization run once a chunk, not every update.
        slow, chunk, slow_direction = jax.lax.cond(
            count % frequency == 0, closed, lambda chunk: (state.slow, chunk, state.slow_direction), chunk)
        return direction, kind(count, fast, second, slow, chunk, slow_direction)

    return optax.GradientTransformation(init_fn, update_fn)


class DeltaState(NamedTuple):
    """`delta_gradient_descent`'s state: the updates made so far, which a scheduled rate reads."""
    updates: jax.Array


def delta_gradient_descent(learning_rate: float | optax.Schedule) -> optax.GradientTransformationExtraArgs:
    """Delta gradient descent (Behrouz et al., Nested Learning, arXiv 2512.24695, eqs. 56-57): each
    matrix steps to the minimizer of `|W x - u|**2 / 2 + |W - W_t|**2 / (2 eta)`, where `x` is the step's
    input and `u = -dL/dy` its output's negative gradient, so the step forgets what `W_t` held along `x`.

    By Sherman-Morrison the minimizer is `W_t (I - eta' x x^T) - eta' dL/dW` with
    `eta' = eta / (1 + eta |x|**2)`, the paper's `eta / (1 + eta)` at its normalized `|x| = 1`. A kernel
    holds its input on axis 0, as a Linen kernel does (`y = x K`), so its step is
    `-eta' (x (x^T K) + dL/dK)` over its other axes. The update takes `inputs`, a tree of `x` per leaf,
    the parameters' structure with None where a leaf has none: that leaf steps by gradient descent, the
    rule at `x = 0`. An update given no inputs, or no parameters, is refused rather than run as plain
    gradient descent.
    """

    def init_fn(params) -> DeltaState:
        del params
        return DeltaState(jnp.zeros([], jnp.int32))

    def update_fn(updates, state, params=None, *, inputs=None, **extra_args):
        # A chain hands every transform each extra argument; the others' are not this one's.
        del extra_args
        if params is None or inputs is None:
            raise ValueError("delta gradient descent steps by each matrix's input and its weights: an update "
                             "takes `params` and `inputs` (None for a leaf with no input)")
        rate = jnp.asarray(learning_rate(state.updates) if callable(learning_rate) else learning_rate)

        def stepped(x, gradient, kernel):
            # A leaf another transform of an `optax.partition` steps reaches this one masked.
            if isinstance(gradient, optax.MaskedNode):
                return gradient
            if x is None:
                return -rate * gradient
            if x.shape != kernel.shape[:1]:
                raise ValueError(f"an input of shape {x.shape} is not the input axis of a kernel shaped "
                                 f"{kernel.shape}")
            shrunk = rate / (1 + rate * jnp.sum(jnp.square(x)))
            along = jnp.tensordot(x, jnp.tensordot(x, kernel, axes=(0, 0)), axes=0)
            return -shrunk * (along + gradient)

        stepped_updates = jax.tree.map(stepped, inputs, updates, params, is_leaf=lambda leaf: leaf is None)
        return stepped_updates, DeltaState(jnp.asarray(optax.safe_increment(state.updates)))

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)




def _coupled_decay(solver: optax.GradientTransformation, weight_decay: float,
                   mask=None) -> optax.GradientTransformation:
    """`solver` after torch's `Adam(weight_decay=...)`, which adds
    `weight_decay * param` to the gradient before the moments read it.

    That is an L2 penalty on the loss, so the moments rescale the decay with
    the rest of the gradient, where adamw decays the weights after
    (torch/optim/adam.py, `_single_tensor_adam`). A zero decay returns
    `solver` itself, so its state keeps optax's layout.
    """
    if not weight_decay:
        return solver
    return optax.chain(optax.add_decayed_weights(weight_decay, mask), solver)


def _adam_chain(moments: optax.GradientTransformation, learning_rate, weight_decay, mask, *,
                coupled: bool) -> optax.GradientTransformation:
    """An Adam variant over `moments` (`scale_by_adam`'s, or `bf16_moments`' stored in bf16): optax.adamw's
    chain, its decay decoupled, or optax.adam's with torch's coupled weight decay (`_coupled_decay`)."""
    if coupled:
        return _coupled_decay(optax.chain(moments, optax.scale_by_learning_rate(learning_rate)), weight_decay,
                              mask)
    return optax.chain(moments, optax.add_decayed_weights(weight_decay, mask),
                       optax.scale_by_learning_rate(learning_rate))


def _adam(learning_rate, b1=0.9, b2=0.999, eps=1e-8, eps_root=0.0, mu_dtype=None, weight_decay=0.0,
          mask=None, *, nesterov: bool = False, nu_dtype=None) -> optax.GradientTransformation:
    """optax.adam over `scale_by_adam`, with torch's coupled weight decay."""
    return _adam_chain(scale_by_adam(b1, b2, eps, eps_root, mu_dtype, nesterov=nesterov, nu_dtype=nu_dtype),
                       learning_rate, weight_decay, mask, coupled=True)


def _adamw(learning_rate, b1=0.9, b2=0.999, eps=1e-8, eps_root=0.0, mu_dtype=None, weight_decay=1e-4,
           mask=None, *, nesterov: bool = False, nu_dtype=None) -> optax.GradientTransformation:
    """optax.adamw over `scale_by_adam`."""
    return _adam_chain(scale_by_adam(b1, b2, eps, eps_root, mu_dtype, nesterov=nesterov, nu_dtype=nu_dtype),
                       learning_rate, weight_decay, mask, coupled=False)


def _stored_adam(moments: Callable[..., optax.GradientTransformation], *, coupled: bool,
                 default_decay: float) -> Callable[..., optax.GradientTransformation]:
    """optax.adam (torch's coupled weight decay) or optax.adamw over `moments`, `scale_by_adam` with its
    moments stored another way, their other options kept."""
    def make(learning_rate, b1=0.9, b2=0.999, eps=1e-8, eps_root=0.0, weight_decay=default_decay, mask=None,
             *, nesterov: bool = False):
        return _adam_chain(moments(b1, b2, eps, eps_root, nesterov), learning_rate, weight_decay, mask,
                           coupled=coupled)
    return make


class PowerProfilesState(NamedTuple):
    """The optimizer state of `power_profiles`, kept beside the wrapped solver's state."""
    updates: jax.Array
    """The number of updates made so far, the t in the averages' power-function profiles."""
    stds: jax.Array
    """The relative standard deviation of each average."""
    powers: jax.Array
    """Each average's γ + 1, the power its decay raises (1 - 1/t) to, solved
    from its std when the state starts: a resumed average decays as it was
    tracked, whatever stds the resuming run configures."""
    averages: tuple[optax.Params, ...]
    inner: optax.OptState


def power_profiles(solver: optax.GradientTransformation,
                   stds: Sequence[float]) -> optax.GradientTransformationExtraArgs:
    """`solver`, keeping one power-function average of the parameters it
    produces per relative standard deviation in `stds`, for post-hoc EMA
    (`dew.averaging`).

    Update t keeps (1 - 1/t)^(γ + 1) of each average and blends in the rest
    of the parameters it just made (Karras et al. 2024, Eq. 127). The
    averages ride in the optimizer state, so they are sharded, placed and
    skipped on a rejected step exactly as its moments are. Each checkpoint
    is also the snapshot of its step (`Checkpoints.profile_steps`), retained
    whole so the state and averages share one atomic save. Each std is rounded to fp32 first, the
    precision the state records it in.
    """
    from dew.averaging import ema_update, exponent, powered_decay

    stds = tuple(float(np.float32(std)) for std in stds)
    if not stds:
        raise ValueError("power_profiles tracks at least one average; name its relative std")
    solver = optax.with_extra_args_support(solver)

    def init_fn(params):
        inner = solver.init(params)
        # Its averages move on the updates `solver` applies, which its state must say (`update_applied`).
        refuse_untold(inner)
        return PowerProfilesState(updates=jnp.zeros([], jnp.int32), stds=jnp.asarray(stds, jnp.float32),
                                  powers=jnp.asarray([exponent(std) + 1 for std in stds], jnp.float32),
                                  averages=tuple(jax.tree.map(jnp.copy, params) for _ in stds), inner=inner)

    def update_fn(updates, state, params=None, **extra_args):
        if params is None:
            raise ValueError("power_profiles averages the parameters, so its update needs them")
        updates, inner = solver.update(updates, state.inner, params, **extra_args)
        produced = stepped(params, updates, state.inner, inner, post_step_order(solver, params))
        # An update `solver` holds back moves no average and no count (`update_applied`).
        done = update_applied(state.inner, inner)
        averages = tuple(jax.tree.map(lambda new, old: jnp.where(done, new, old), ema_update(
            average, produced, powered_decay(state.powers[index])(state.updates)), average)
            for index, average in enumerate(state.averages))
        return updates, PowerProfilesState(state.updates + done.astype(state.updates.dtype), state.stds,
                                           state.powers, averages, inner)

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def scale_by_trust_ratio(min_norm: float = 0.0, trust_coefficient: float = 1.0,
                         eps: float = 0.0) -> optax.GradientTransformation:
    """optax's `scale_by_trust_ratio`, LAMB's (You et al., arXiv 1904.00962), each stored layer's
    own: a stage-local run's leaf takes one ratio a layer, of that layer's norms (`layers_of`), and
    any other leaf its own, as optax's does."""
    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("the trust ratio reads the parameters; pass them to the update")

        def scaled(path, update, param):
            stacked = layers_of(path)[1]
            param_norm, update_norm = (layer_norms(leaf, stacked, min_norm) for leaf in (param, update))
            # The update over its own norm, then the parameters' norm: the ratio's product with no quotient of
            # two norms formed first, which passes float32 where a backend keeps an update's subnormal
            # squares (a norm near 1e-22 beside one near 1e19).
            scaled = update / (update_norm + eps) * (trust_coefficient * param_norm)
            # A layer whose parameters or update are zero would never move: it keeps its update.
            return jnp.where((param_norm == 0.0) | (update_norm == 0.0), update, scaled)
        return jax.tree_util.tree_map_with_path(scaled, updates, params), state

    return optax.GradientTransformation(optax.init_empty_state, update_fn)


def _lamb(learning_rate, b1=0.9, b2=0.999, eps=1e-6, eps_root=0.0, weight_decay=0.0, mask=None):
    """optax.lamb, its trust ratio each stored layer's (`scale_by_trust_ratio`)."""
    return optax.chain(optax.scale_by_adam(b1=b1, b2=b2, eps=eps, eps_root=eps_root),
                       optax.add_decayed_weights(weight_decay=weight_decay, mask=mask),
                       scale_by_trust_ratio(), optax.scale_by_learning_rate(learning_rate))


def _rate_only(learning_rate: optax.ScalarOrSchedule) -> optax.GradientTransformation:
    """A param group's rate over a direction a solve before the groups made (`dew.gauss_newton`)."""
    return optax.scale_by_learning_rate(learning_rate)


STORED_MOMENTS: dict[str, Callable[..., optax.GradientTransformation]] = {
    "bfloat16": bf16_moments, "int8": int8_moments}
"""The moments' storage each `Adam.state_dtype` but float32 builds: `scale_by_adam` with its moments stored in
bf16 (`bf16_moments`) or in 8 bits (`int8_moments`), its other options kept."""


def with_bounds(opt_state: optax.OptState, bounds: Mapping[str, tuple[float, float]]) -> optax.OptState:
    """`opt_state` with each bounded param group's clamp (`BoundsState`) set to `bounds`' interval for its
    group, by name, each leaf's in its own dtype and placement: a resumed run clamps to the interval it
    states, as it steps at the rate it states (`with_rates`)."""
    def put(path: jax.tree_util.KeyPath, node):
        if not isinstance(node, BoundsState):
            return node
        group = group_named(path, bounds)
        if group is None:
            return node
        return node._replace(bounds={name: placed_like(bounds[group], held)
                                     for name, held in node.bounds.items()})

    return jax.tree_util.tree_map_with_path(put, opt_state,
                                            is_leaf=lambda node: isinstance(node, BoundsState))


def _keep_within(lower: float, upper: float) -> optax.GradientTransformation:
    """Clamp each parameter of a group into `[lower, upper]` once its update has moved it.

    torch recipes clamp parameters in place after `optimizer.step()`, as
    DCLS's `clamp_parameters` does its kernel positions. The update passes
    through and the clamp rides the state (`BoundsState`), which `stepped`
    applies to the stepped weights exactly, after the group's other post-step
    effects (QK-Clip's rescale), so a group's projection reaches its
    parameters alone. optax's `projections.projection_box` clamps a parameter
    tree outside the chain, where it would reach every group at once.
    """
    if not lower < upper:
        raise ValueError(f"the bounds run from a lower to a higher value, got [{lower}, {upper}]")

    def init_fn(params) -> BoundsState:
        return BoundsState(jnp.zeros([], jnp.int32), {
            jax.tree_util.keystr(layer): jnp.asarray([lower, upper], leaf.dtype)
            for path, leaf in jax.tree_util.tree_leaves_with_path(params) for layer in layers_of(path)[0]})

    def update_fn(updates, state, params=None):
        del params
        return updates, state._replace(steps=optax.safe_increment(state.steps))

    return optax.GradientTransformation(init_fn, update_fn)


_DECAY_MASK = tyro.constructors.PrimitiveConstructorSpec(
    nargs=1,
    metavar="JSON",
    instance_from_str=lambda args: json.loads(args[0]),
    is_instance=lambda value: isinstance(value, (dict, bool)),
    str_from_instance=lambda value: [json.dumps(value)],
)

DecayMask = Annotated[Mapping[str, object] | bool, _DECAY_MASK]
"""A decay's mask as Optax's decay takes it (`optax.add_decayed_weights`' `mask`): a tree of booleans by
parameter name, a prefix of the parameters' tree, or one boolean over all of them; on the command line one
JSON value."""


def _checked_decay_mask(mask: DecayMask | None, spared: bool, owner: str) -> None:
    """Refuse a decay mask (`OptimConfig.decay_mask`) beside a decay that spares, which writes its own over
    it, or one that is neither a boolean nor a tree of them."""
    if mask is None:
        return
    if spared:
        raise ValueError(f"{owner} spares norms and biases from its decay, which writes its own mask over "
                         "decay_mask: set decay_norms_and_biases to decay where decay_mask says")
    if type(mask) is bool:
        return
    leaves = jax.tree.leaves(mask, is_leaf=lambda leaf: leaf is None)
    if not isinstance(mask, Mapping) or not leaves or not all(type(leaf) is bool for leaf in leaves):
        raise ValueError(f"{owner}'s decay_mask is a boolean or a tree of them by parameter name, got "
                         f"{mask!r}")


def _decay_masked(mask: DecayMask | None, optimizer: OptimizerSpec) -> dict[str, DecayMask]:
    """The mask the optimizer's decay takes (`decay_mask`) by its own keyword (`OptimizerSpec.masked_by`),
    where it is given; refused for an optimizer that takes none."""
    keyword = optimizer.masked_by()
    if mask is None:
        return {}
    if keyword is None:
        raise ValueError(f"{type(optimizer).__name__} takes no decay mask: its decay_mask is none it reads")
    return {keyword: mask}


@dataclasses.dataclass(frozen=True)
class ParamGroup:
    """A group of parameters the optimizer updates with their own learning
    rate, momentum, weight decay and bounds.

    `patterns` are `fnmatch` patterns matched against a parameter's path,
    which is its dict keys joined by '/' (`layers_3/self_attn/q_proj/kernel`);
    `*` also matches '/'. A parameter belongs to the first group in
    `OptimConfig.param_groups` that has a pattern it matches, as in
    lm-engine, and a parameter that matches no group raises `ValueError`.

    The group's learning rate is its own `schedule` (the config's rate, `OptimConfig.rate`, when
    None) times `learning_rate_multiplier`. `b1` schedules the first-moment
    decay of adam, adamw and lamb, as torch's `OneCycleLR(cycle_momentum=True)`
    cycles Adam's beta1; None keeps the optimizer's own. `weight_decay`
    replaces the config's weight decay; None keeps it. For 'adam' that decay
    is torch's coupled L2 (`_coupled_decay`), and for 'adamw' the decoupled
    one. `bounds` clamps each parameter into `[lower, upper]` after every
    update (`_keep_within`).
    """

    name: str
    patterns: tuple[str, ...] = ()
    learning_rate_multiplier: float = 1.0
    weight_decay: float | None = None
    decay_norms_and_biases: bool = True
    """Whether the group's decay applies to its biases and vectors too (`weight_decay_mask`). A group decays
    every parameter it claims, as a torch optimizer's parameter group does, so a run's groups mirror the
    reference's own groups (lm_engine's, a torch recipe's); the split an ungrouped optimizer takes
    (`OptimConfig.decay_norms_and_biases` False) is the groups' only where they say so (False)."""
    schedule: ScheduleBase | None = None
    b1: ScheduleBase | None = None
    bounds: tuple[float, float] | None = None
    fresh: bool = False
    """Whether the group claims the modules its run draws fresh beside a loaded base, ahead of its own
    `patterns` (`Objective.fresh_modules`): what `OptimConfig.with_fresh` names before a run records
    the group."""
    decay_mask: DecayMask | None = None
    """The parameters the group's decay applies to where it decays them (`decay_norms_and_biases`): a tree of
    booleans by parameter name, a prefix of its parameters' tree, as Optax's decay takes its mask
    (`optax.add_decayed_weights`); None decays every parameter it claims. An earlier run's mask among its
    optimizer's options (`dew.config.earlier`)."""

    def __post_init__(self):
        object.__setattr__(self, "patterns", tuple(self.patterns))
        if not self.patterns and not self.fresh:
            raise ValueError(f"param group {self.name!r} matches no pattern")
        _checked_decay_mask(self.decay_mask, not self.decay_norms_and_biases, f"param group {self.name!r}")
        if self.learning_rate_multiplier <= 0:
            raise ValueError(
                f"param group {self.name!r} scales the learning rate by a positive "
                f"number, got {self.learning_rate_multiplier}")
        if self.bounds is not None:
            lower, upper = self.bounds
            object.__setattr__(self, "bounds", (lower, upper))
            if not lower < upper:
                raise ValueError(f"param group {self.name!r} bounds its parameters from a lower to a "
                                 f"higher value, got {self.bounds}")

    def solver(self, make: Callable[..., optax.GradientTransformation],
               learning_rate: float | ScheduleBase, steps: int | None,
               opts: Mapping[str, object], *, clocked: bool = False, stated: bool = False
               ) -> optax.GradientTransformation:
        """Build this group's optimizer: `make` at the group's rate (`learning_rate`, as its config resolves
        it, `OptimConfig.grouped_rates`), its fields held in state
        (`scheduled_solver`, `stated` as there), with the group's `b1` schedule and `bounds`, over a run of
        `steps` updates, or of the progress of a `clocked` one.

        A `b1` schedule replaces any `b1` in `opts`, and needs a `make` that
        names a `b1` argument (adam, adamw, lamb; not muon).
        """
        if self.b1 is not None and 'b1' not in inspect.signature(make).parameters:
            raise ValueError(f"param group {self.name!r} schedules b1, and its optimizer "
                             f"takes no b1 (adam, adamw and lamb do)")
        solver = scheduled_solver(make, learning_rate, steps, opts, self.b1,
                                  self.learning_rate_multiplier, clocked=clocked, stated=stated)
        if self.bounds is not None:
            solver = optax.chain(solver, _keep_within(*self.bounds))
        return solver

    @classmethod
    def mup(cls, width_multiplier: float) -> tuple[ParamGroup, ...]:
        """Return lm-engine's muP parameter groups, in lm-engine's order.

        The groups are: norms, biases and `dt_bias` at the base rate without
        weight decay; the token embeddings at the base rate with weight decay;
        and everything else, including the router, `A_log`, `D` and the conv
        taps, at the base rate divided by `width_multiplier`.
        `width_multiplier` is lm-engine's m_width, which is the model's
        `logits_scaling`.
        """
        # lm-engine's configs/param-groups/mup.yml at 45b6b57b.
        return (
            cls("no_weight_decay", NO_DECAY_PATTERNS, weight_decay=0.0),
            cls("normal", ("*embed_tokens/*",)),
            cls("mup", ("*",), learning_rate_multiplier=1 / width_multiplier),
        )


NO_DECAY_PATTERNS = ("*/bias", "*/scale", "*norm/weight", "*/dt_bias")
"""What lm-engine's `no_weight_decay` group holds (configs/param-groups/
mup.yml at 45b6b57b): biases, every norm's weight (an RMSNorm keeps `scale`
here, Mamba-2's gated norm `weight`) and Mamba-2's `dt_bias`."""


def param_labels(groups: Sequence[ParamGroup]):
    """The `optax.multi_transform` labeller: each leaf's first matching group."""
    # The first match wins, as in lm-engine's optimization/params_group.py at
    # 45b6b57b.
    def labels(params):
        def named(path: jax.tree_util.KeyPath) -> str:
            name = parameter_name(path)
            for group in groups:
                if any(fnmatch.fnmatchcase(name, pattern) for pattern in group.patterns):
                    return group.name
            raise ValueError(
                f"parameter {name} matches no param group's patterns; add a "
                f"catch-all group, patterns=('*',), if that is intended")

        def label(path: jax.tree_util.KeyPath, _) -> str:
            # A stage-local run's leaf is its stored layers', which one solver steps together.
            layers = layers_of(path)[0]
            found = {named(layer) for layer in layers}
            if len(found) > 1:
                raise ValueError(
                    f"the layers {sorted(parameter_name(layer) for layer in layers)}, which a "
                    f"pipeline over the stage axis stacks in one leaf, fall in the param groups "
                    f"{sorted(found)}; give a run's like layers one group, or train without a stage axis")
            return found.pop()
        return jax.tree_util.tree_map_with_path(label, params)
    return labels


def _after(progress: jax.Array, start: jax.Array) -> jax.Array:
    """How far a run at `progress` stands through the piece from `start` to its end, 0 to 1."""
    return jnp.clip((progress - start) / jnp.maximum(1.0 - start, jnp.finfo(progress.dtype).tiny), 0.0, 1.0)


def _floor(rates: Rates) -> jax.typing.ArrayLike:
    """A cosine's floor, its end value's share of its peak (none at a zero peak, as Optax forms it), from
    `rates` as they stand, a solver's operands or the configured fields: a solver set to other rates decays
    to their end value, where the configured ratio held it to the one its program was built at."""
    peak, end = rates['peak_value'], rates['end_value']
    if isinstance(peak, int | float) and isinstance(end, int | float):
        return 0.0 if peak == 0.0 else end / peak
    return jnp.where(peak == 0, 0.0, end / jnp.where(peak == 0, 1, peak))


@dataclasses.dataclass(frozen=True)
class Cosine(Peaked):
    """A linear warmup from `init_value` to `peak_value`, then a cosine decay to `end_value` at
    step `decay_steps`, or at the run's end when that is None.

    It is `optax.warmup_cosine_decay_schedule`.
    `warmup_steps` must be smaller than the decay horizon in schedule steps.
    """

    warmup_steps: int | str
    """Its warmup in its own steps, or a share of the run such as `5%` (`ScheduleBase._warmup`): stated,
    as `optax.warmup_cosine_decay_schedule` takes it, which has no default either."""
    end_value: float = dataclasses.field(default=0.0, metadata={'rate': True})
    init_value: float = dataclasses.field(default=0.0, metadata={'rate': True})
    decay_steps: int | None = None

    def warmup(self, steps: int | None) -> int:
        return self._warmup(self.warmup_steps, steps, self.decay_steps)

    def run_relative(self) -> bool:
        return self.decay_steps is None

    def written_warmup(self) -> int | str | float | None:
        return self.warmup_steps

    def marks(self) -> dict[str, int]:
        warmup = self.warmup_steps
        return {"warmup": warmup * self.every} if isinstance(warmup, int) and warmup else {}

    def progressed(self, rates: Rates, progress: jax.Array, updates: jax.Array,
                   marks: Mapping[str, jax.Array]) -> jax.Array:
        """Its warmup, then its cosine decay from where the warmup ended to the run's end."""
        if isinstance(self.warmup_steps, str) and share(self.warmup_steps) >= 1:
            raise ValueError(f"Cosine's warmup of {self.warmup_steps} leaves its run no decay")
        through, over, start = self._warm(self.warmup_steps, progress, updates, marks)
        # `values`' optax pieces, each read at the fraction of its own span the run stands through.
        warm = optax.linear_schedule(rates['init_value'], rates['peak_value'], 1)(through)
        decayed = optax.cosine_decay_schedule(rates['peak_value'], 1, _floor(rates))(_after(progress, start))
        return jnp.where(over, decayed, warm)

    def horizons(self, steps: int | None) -> dict[str, int | float]:
        own = self._own(steps)
        decay_steps = self._horizon(own if self.decay_steps is None else self.decay_steps, "decay_steps")
        warmup = self.warmup(own)
        if warmup >= decay_steps:
            raise ValueError(f"Cosine needs warmup_steps={self.warmup_steps} smaller than "
                             f"decay_steps={decay_steps}")
        return {"warmup": warmup, "decay_steps": decay_steps}

    def values(self, horizons: Mapping[str, Horizon], rates: Rates | None = None
               ) -> optax.Schedule:
        rates = self.rates() if rates is None else rates
        warmup, decay_steps = horizons["warmup"], horizons["decay_steps"]
        # `optax.warmup_cosine_decay_schedule`'s own pieces, joined as it joins them, its floor's ratio the
        # rates' own (`_floor`).
        return joined([
            ramp(rates['init_value'], rates['peak_value'], warmup),
            cosine(rates['peak_value'], decay_steps - warmup, _floor(rates)),
        ], [warmup])


@dataclasses.dataclass(frozen=True)
class PowerTail:
    """The linear tail of a power schedule, from the power law's rate at step
    `start` to `end_value` at step `steps`, or at the run's end when that is None."""

    start: int
    steps: int | None = None
    end_value: float = dataclasses.field(default=0.0, metadata={'rate': True})


@dataclasses.dataclass(frozen=True)
class Power(Peaked):
    """lm-engine's power schedule (`power_schedule`), a power law of the step after a linear warmup.

    After the warmup, the rate is min(peak_value, a * (step * c) ** b). With a
    `tail`, a linear decay follows the power law, as in the last 29% of
    Rigel's run. lm-engine's examples set `a` to 4 * batch size and `c` to
    the tokens per step.
    """

    warmup_steps: int | str
    """Its warmup in its own steps, or a share of the run such as `5%` (`ScheduleBase._warmup`)."""
    a: float = dataclasses.field(metadata={'rate': True})
    b: float = -0.51
    c: float = 1.0
    tail: PowerTail | None = None

    def warmup(self, steps: int | None) -> int:
        return self._warmup(self.warmup_steps, steps, None if self.tail is None else self.tail.steps)

    def peak(self) -> float:
        """`peak_value`, the cap the power law climbs to."""
        return self.peak_rate()

    def run_relative(self) -> bool:
        return isinstance(self.warmup_steps, str) or (self.tail is not None and self.tail.steps is None)

    def written_warmup(self) -> int | str | float | None:
        return self.warmup_steps

    def marks(self) -> dict[str, int]:
        tail = self.tail
        return {"tail": tail.start * self.every} if tail is not None and tail.steps is None else {}

    def progressed(self, rates: Rates, progress: jax.Array, updates: jax.Array,
                   marks: Mapping[str, jax.Array]) -> jax.Array:
        """Its power law of its updates after its warmup, and its tail from `tail.start` to the run's end.
        A warmup written as a share of the run rises over that share of the progress to the law's value
        at the update it reaches, the law scaled by how far through it the run stands."""
        count = self._counted(updates)
        law = power_law(rates['peak_value'], rates['a'], self.b, self.c)
        written = self.warmup_steps
        if isinstance(written, str):
            through, _, _ = self._warm(written, progress, updates, marks)
            value = law(jnp.maximum(count, 1)) * through
        elif written:
            value = jnp.where(count < written, optax.linear_schedule(0.0, law(written), written)(count),
                              law(count))
        else:
            value = law(count)
        tail = self.tail
        if tail is None:
            return value
        start = law(tail.start)
        if tail.steps is None:
            through_tail = _after(progress, marks["tail"])
            decayed = optax.linear_schedule(start, rates['tail.end_value'], 1)(through_tail)
        else:
            decayed = optax.linear_schedule(start, rates['tail.end_value'], tail.steps - tail.start)(
                count - tail.start)
        return jnp.where(count >= tail.start, decayed, value)

    def horizons(self, steps: int | None) -> dict[str, int | float]:
        own = self._own(steps)
        tail, warmup = self.tail, self.warmup(own)
        if tail is None:
            return {"warmup": warmup}
        decay_end = self._horizon(own if tail.steps is None else tail.steps, "tail.steps")
        ordered("the linear tail runs from decay_start past the warmup to a later decay_end", warmup,
                tail.start, decay_end)
        return {"warmup": warmup, "decay_start": tail.start, "decay_end": decay_end}

    def values(self, horizons: Mapping[str, Horizon], rates: Rates | None = None
               ) -> optax.Schedule:
        rates = self.rates() if rates is None else rates
        tail = self.tail
        warmup = horizons["warmup"]
        if tail is None:
            return power_schedule(rates['peak_value'], warmup, rates['a'], self.b, self.c)
        return power_schedule(rates['peak_value'], warmup, rates['a'], self.b, self.c,
                              decay_start=horizons["decay_start"], decay_end=horizons["decay_end"],
                              end_value=rates['tail.end_value'])


@dataclasses.dataclass(frozen=True)
class Linear(Peaked):
    """lm-engine's linear schedule (`linear_schedule`), with a warmup, a constant rate and a linear decay.

    The rate warms up from zero to `peak_value`, stays constant until
    `decay_start` (the end of the warmup when None), then falls linearly to
    `end_value` at `decay_steps` (the run's end when None).
    """

    warmup_steps: int | str = 0
    """Its warmup in its own steps, or a share of the run such as `5%` (`ScheduleBase._warmup`)."""
    decay_start: int | None = None
    decay_steps: int | None = None
    end_value: float = dataclasses.field(default=0.0, metadata={'rate': True})

    def warmup(self, steps: int | None) -> int:
        return self._warmup(self.warmup_steps, steps, self.decay_steps)

    def run_relative(self) -> bool:
        return self.decay_steps is None

    def written_warmup(self) -> int | str | float | None:
        return self.warmup_steps

    def marks(self) -> dict[str, int]:
        warmup, start = self.warmup_steps, self.decay_start
        return {**({"warmup": warmup * self.every} if isinstance(warmup, int) and warmup else {}),
                **({"decay_start": start * self.every} if start is not None else {})}

    def progressed(self, rates: Rates, progress: jax.Array, updates: jax.Array,
                   marks: Mapping[str, jax.Array]) -> jax.Array:
        """Its warmup, its constant rate to `decay_start` (the warmup's end where None), and its linear
        decay from there to the run's end."""
        through, over, start = self._warm(self.warmup_steps, progress, updates, marks)
        decaying = over
        if self.decay_start is not None:
            decaying, start = self._counted(updates) >= self.decay_start, marks["decay_start"]
        peak = rates['peak_value']
        # `linear_schedule`'s optax pieces, each read at the fraction of its own span the run stands through.
        decayed = optax.linear_schedule(peak, rates['end_value'], 1)(_after(progress, start))
        warm = optax.linear_schedule(0.0, peak, 1)(through)
        return jnp.where(decaying, decayed, jnp.where(over, peak, warm))

    def horizons(self, steps: int | None) -> dict[str, int | float]:
        own = self._own(steps)
        warmup = self.warmup(own)
        start = warmup if self.decay_start is None else self.decay_start
        decay_end = self._horizon(own if self.decay_steps is None else self.decay_steps, "decay_steps")
        ordered("the linear decay runs from past the warmup to a later step", warmup, start, decay_end)
        return {"warmup": warmup, "decay_start": start, "decay_end": decay_end}

    def values(self, horizons: Mapping[str, Horizon], rates: Rates | None = None
               ) -> optax.Schedule:
        rates = self.rates() if rates is None else rates
        return linear_schedule(rates['peak_value'], horizons["warmup"], horizons["decay_start"],
                               horizons["decay_end"], end_value=rates['end_value'])


@dataclasses.dataclass(frozen=True)
class OneCycle(Peaked):
    """torch's `OneCycleLR` with its default two phases and cosine annealing.

    The value follows a half cosine from `init_value` to `peak_value` at step
    `warmup_fraction * steps - 1`, then another to `end_value` at the run's last
    step, `steps - 1`, and holds `end_value` after it, where torch raises. `init_value`
    is torch's `max_lr / div_factor` (`peak_value / 25` when None) and `end_value` its
    `init_value / final_div_factor` (`init_value / 1e4` when None). Adam's momentum cycle
    under `cycle_momentum=True` is `OneCycle(peak_value=0.85, init_value=0.95,
    end_value=0.95)` as a group's `b1`.

    optax's `cosine_onecycle_schedule` places its phase boundaries at
    `pct_start * steps` and `steps`, one step later than torch's
    (torch/optim/lr_scheduler.py, `OneCycleLR.__init__`), so its rate peaks
    one step late and it cannot reproduce a torch run.
    """

    init_value: float | None = dataclasses.field(default=None, metadata={'rate': True})
    end_value: float | None = dataclasses.field(default=None, metadata={'rate': True})
    warmup_fraction: float | str = 0.3
    """The share of the run its rise lasts, torch's `pct_start`: a fraction, or a share such as `30%`."""

    def rates(self) -> dict[str, float]:
        """The peak, and the init and end values with torch's derived defaults resolved."""
        peak = self.peak_rate()
        init = peak / 25 if self.init_value is None else self.init_value
        return {'peak_value': peak, 'init_value': init,
                'end_value': init / 1e4 if self.end_value is None else self.end_value}

    def _rise(self, steps: int) -> float:
        """The step its rate peaks at over a run of `steps`, torch's phase end, kept a float as torch
        keeps it."""
        fraction = self.warmup_fraction
        return (share(fraction) if isinstance(fraction, str) else fraction) * steps - 1

    def warmup(self, steps: int | None) -> int:
        """The steps of its rise, to the whole step its rate peaks at (`_rise`)."""
        return round(self._rise(self._horizon(steps, "trainer.steps")))

    def run_relative(self) -> bool:
        return True

    def written_warmup(self) -> int | str | float | None:
        return self.warmup_fraction

    def progressed(self, rates: Rates, progress: jax.Array, updates: jax.Array,
                   marks: Mapping[str, jax.Array]) -> jax.Array:
        """Its rise over `warmup_fraction` of the run's progress, then its fall to the run's end, each a
        half cosine as over a run of steps; torch's peak a step before the share's end and its last
        value a step before the run's are the share's and the run's ends here."""
        fraction = self.warmup_fraction
        rise = share(fraction) if isinstance(fraction, str) else fraction
        if not 0 < rise < 1:
            raise ValueError(f"a one-cycle schedule with warmup fraction {fraction} has no rise or no fall")

        at = jnp.clip(progress, 0.0, 1.0)
        return jnp.where(at <= rise, anneal(rates['init_value'], rates['peak_value'], at, rise),
                         anneal(rates['peak_value'], rates['end_value'], at - rise, 1 - rise))

    def horizons(self, steps: int | None) -> dict[str, int | float]:
        steps = self._horizon(self._own(steps), "trainer.steps")
        rise, last = self._rise(steps), steps - 1
        if not 0 < rise < last:
            raise ValueError(f"a one-cycle schedule over {steps} steps with warmup fraction "
                             f"{self.warmup_fraction} has no rise or no fall; give it more steps")
        return {"rise": rise, "last": last}

    def values(self, horizons: Mapping[str, Horizon], rates: Rates | None = None
               ) -> optax.Schedule:
        rates = self.rates() if rates is None else rates
        # A fresh stated state's horizons are none (`_Rate.init`): its rate there is never stepped at.
        rise, last = horizons["rise"], horizons["last"]
        held = jnp.where(jnp.asarray(rise) > 0, rise, 1)
        # Each phase a half cosine (`anneal`); torch's own form put the run's first rate 25 times further
        # from float64 than optax's cosine decay.
        def value(count) -> jax.Array:
            # The default float: float32 in a run, float64 where a test reads the definition under x64.
            step = jnp.minimum(jnp.asarray(count, float), last)
            fall = jnp.where(last - rise > 0, last - rise, 1)
            return jnp.where(step <= rise, anneal(rates['init_value'], rates['peak_value'], step, held),
                             anneal(rates['peak_value'], rates['end_value'], step - rise, fall))

        return value


@dataclasses.dataclass(frozen=True)
class Exponential(ScheduleBase):
    """A geometric decay from `offset + init_value` to `offset + end_value` over
    `decay_steps` steps (the run's when None), then constant.

    Up to `decay_steps`, the value at step t is
    `offset + init_value * (end_value / init_value) ** (t / decay_steps)`. That is torch's
    `ExponentialLR` with `gamma = (end_value / init_value) ** (1 / decay_steps)`, stepped
    `decay_steps` times and then no more, plus `offset`. It is
    `optax.exponential_decay` with `end_value` as its bound. SNN-delays anneals
    DCLS's kernel width this way, the raw width decaying and a constant
    added to it.
    """

    init_value: float = dataclasses.field(metadata={'rate': True})
    end_value: float = dataclasses.field(metadata={'rate': True})
    decay_steps: int | None = None
    offset: float = dataclasses.field(default=0.0, metadata={'rate': True})

    def peak(self) -> float:
        """Its higher end, `offset` added."""
        return self.offset + max(self.init_value, self.end_value)

    def run_relative(self) -> bool:
        return self.decay_steps is None

    def progressed(self, rates: Rates, progress: jax.Array, updates: jax.Array,
                   marks: Mapping[str, jax.Array]) -> jax.Array:
        """Its geometric decay over the run's progress: `init_value * (end_value / init_value) ** progress`,
        plus `offset`."""
        if self.init_value <= 0 or self.end_value <= 0:
            raise ValueError(f"an exponential decay needs positive init_value and end_value, got "
                             f"{self.init_value} and {self.end_value}")
        ratio = self.end_value / self.init_value
        return rates['offset'] + rates['init_value'] * ratio ** jnp.clip(progress, 0.0, 1.0)

    def horizons(self, steps: int | None) -> dict[str, int | float]:
        own = self._own(steps)
        span = self._horizon(own if self.decay_steps is None else self.decay_steps, "decay_steps")
        if span <= 0 or self.init_value <= 0 or self.end_value <= 0:
            raise ValueError(f"an exponential decay needs positive steps, init_value and end_value, got "
                             f"{span}, {self.init_value} and {self.end_value}")
        return {"decay_steps": span}

    def values(self, horizons: Mapping[str, Horizon], rates: Rates | None = None
               ) -> optax.Schedule:
        rates = self.rates() if rates is None else rates
        span, ratio = horizons["decay_steps"], self.end_value / self.init_value
        init, end = rates['init_value'], rates['end_value']
        # `optax.exponential_decay(init, span, ratio, end_value=end)`, its arithmetic Optax's, with `span`
        # an operand, its ratio the configured fields' rounded once as Optax's is (formed from the rounded
        # rate operands it ran past the scheduled-rate gate): set to other rates, it holds at their end.
        bound = jnp.maximum if ratio < 1.0 else jnp.minimum

        def decay(count):
            decayed = jnp.where(count <= 0, init, init * jnp.power(ratio, count / jnp.maximum(span, 1)))
            return bound(decayed, end)

        return lambda count: rates['offset'] + decay(count)


if TYPE_CHECKING:
    # tyro reads the runtime annotation, a Union of the aliased schedules (a record's), or a subcommand per
    # schedule (a command line's), and a type checker cannot read a variable in a type expression. Both get
    # what they need: the base class statically, the union at runtime, once every schedule above is defined
    # (`dew.registry.schedules`).
    type ScheduleSpec = ScheduleBase
    type ScheduleChoices = ScheduleBase
else:
    ScheduleSpec = schedules.union
    ScheduleChoices = schedules.subcommands

DEFAULT_RATE = 2.7e-4
"""The learning rate a config that sets none takes for a first-order optimizer
(`OptimConfig.lr`)."""

def _moment_dtypes(state_dtype: str | tuple[str | None, str | None]) -> dict[str, str | None]:
    """The first and second moments' dtypes a held `state_dtype` keeps them in, as optax's `mu_dtype` and
    `nu_dtype` take them: both float32, both the parameters' ("params", None), or the pair as stated."""
    if isinstance(state_dtype, str):
        held = None if state_dtype == "params" else state_dtype
        return {"mu_dtype": held, "nu_dtype": held}
    first, second = state_dtype
    return {"mu_dtype": first, "nu_dtype": second}


@dataclasses.dataclass(frozen=True)
class OptimizerSpec:
    """An optimizer and its own settings, each a field of its own class (`AdamW`, `Muon`, ...), which
    `OptimConfig` builds at its rate, schedule, param groups and clipping (`OptimConfig.build`): the
    settings one optimizer takes are its class's, so no setting is given an optimizer that ignores it."""

    OWN_RATE: ClassVar[float] = DEFAULT_RATE
    """The rate a config that states none runs at (`OptimConfig.lr`)."""
    STACKED: ClassVar[bool] = False
    """Whether every rule of it reads a stage-local run's stacked leaf as its stored layers (`layers_of`): a
    run of one keeps its pipelined runs stage-local; any other's is read by its state's transforms
    (`dew.training.stages.whole_reading`). Stated by each of Dew's own that does, which the stage-local
    tests hold layer by layer, and never inherited (`__init_subclass__`): a spec of a user's own states
    none, so its build is read (train 1504's F2: one returning optax.lamb, trusted, took one trust ratio
    across a stack's layers, as one subclassing AdamW to return it did; its review)."""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # Each spec states its own: a subclass's `factory` may build another solver than its base's.
        if "STACKED" not in vars(cls):
            cls.STACKED = False

    def factory(self) -> Callable[..., optax.GradientTransformation]:
        """The function that builds it at a rate, its settings `options` (`scheduled_solver`)."""
        raise NotImplementedError

    def options(self) -> Mapping[str, object]:
        """Its settings as its `factory` takes them."""
        return {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}

    def transform(self, learning_rate: optax.ScalarOrSchedule) -> optax.GradientTransformation:
        """It alone at `learning_rate`, no schedule, group or clip of a config's around it."""
        return self.factory()(learning_rate, **self.options())

    def spares(self) -> bool:
        """Whether its decay takes timm's split (`weight_decay_mask`) unless a run says otherwise
        (`OptimConfig.decay_norms_and_biases`): a factory that takes a decay mask."""
        return self.masked_by() is not None

    def masked_by(self) -> str | None:
        """The keyword its factory takes a decay mask by (`OptimConfig.decay_mask`): `mask`, Optax's, where
        it takes one; None where it takes none."""
        return 'mask' if 'mask' in inspect.signature(self.factory()).parameters else None


@dataclasses.dataclass(frozen=True)
class Adam(OptimizerSpec):
    """optax.adam over `scale_by_adam`, its `weight_decay` torch's coupled L2 penalty, added to the gradient
    before the moments read it; `state_dtype` the moments' storage: float32 whatever the parameters', bfloat16
    stochastically rounded (`dew._moments.bf16_moments`), int8 blockwise (`dew._moments.int8_moments`,
    bitsandbytes' and torchao's 8-bit Adam), a quarter of float32's, or the parameters' own ("params", a
    float64 run's float64)."""

    STACKED: ClassVar[bool] = True

    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    eps_root: float = 0.0
    weight_decay: float = 0.0
    nesterov: bool = False
    state_dtype: Literal["float32", "bfloat16", "int8", "params"] | tuple[str | None, str | None] = "float32"
    """The moments' storage: float32, bfloat16 stochastically rounded, int8 blockwise, the parameters' own
    ("params"), or the first and second moments' own dtypes, each None for the parameters' (a run saved with
    them apart)."""

    COUPLED: ClassVar[bool] = True

    def factory(self) -> Callable[..., optax.GradientTransformation]:
        if self.state_dtype in STORED_MOMENTS:
            return _stored_adam(STORED_MOMENTS[self.state_dtype], coupled=self.COUPLED,
                                default_decay=self.weight_decay)
        return _adam if self.COUPLED else _adamw

    def options(self) -> Mapping[str, object]:
        opts = {name: value for name, value in super().options().items() if name != "state_dtype"}
        if self.state_dtype in STORED_MOMENTS:
            return opts
        return {**opts, **_moment_dtypes(self.state_dtype)}


@dataclasses.dataclass(frozen=True)
class AdamW(Adam):
    """optax.adamw over `scale_by_adam`: `Adam` with its decay decoupled from the gradient, 1e-4 by
    default."""

    weight_decay: float = 1e-4
    COUPLED: ClassVar[bool] = False
    STACKED: ClassVar[bool] = True


@dataclasses.dataclass(frozen=True)
class Lamb(OptimizerSpec):
    """optax.lamb, its trust ratio each stored layer's (`scale_by_trust_ratio`)."""

    STACKED: ClassVar[bool] = True

    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-6
    eps_root: float = 0.0
    weight_decay: float = 0.0

    def factory(self) -> Callable[..., optax.GradientTransformation]:
        return _lamb


@dataclasses.dataclass(frozen=True)
class Muon(OptimizerSpec):
    """Muon over the matrices and AdamW over the rest, on one schedule (`_muon_groups`): Newton-Schulz's
    coefficients `ns_coeffs` (a triple, a schedule of them or a preset's name) over `ns_steps` iterations,
    momentum `beta`, the AdamW group's `adam_*`; it decays every parameter it updates, norms and biases
    among them, as Moonlight does (arXiv 2502.16982, 2.2); its moments float32, or the parameters' own
    (`state_dtype` "params", a float64 run's float64)."""

    STACKED: ClassVar[bool] = True

    weight_decay: float = 0.0
    adam_weight_decay: float | None = None
    ns_coeffs: tuple[float, ...] | tuple[tuple[float, float, float], ...] | str = NEWTON_SCHULZ
    ns_steps: int = 5
    beta: float = 0.95
    eps: float = 1e-8
    nesterov: bool = True
    adaptive: bool = False
    preconditioning: Preconditioning = "frobenius"
    consistent_rms: float | None = None
    ns_precision: str | None = None
    """A `jax.lax.DotAlgorithmPreset` by its name, the Newton-Schulz products' precision; None JAX's."""
    per_head: Mapping[str, int] | None = None
    neuron_beta2: float | None = None
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    adam_eps_root: float = 0.0
    adam_learning_rate: float | None = None
    ns_group: int | None = None
    state_dtype: Literal["float32", "params"] | tuple[str | None, str | None] = "float32"
    """The moments' dtypes: float32, the parameters' own ("params"), or the first and second moments' own,
    each None for the parameters' (a run saved with them apart)."""

    def factory(self) -> Callable[..., optax.GradientTransformation]:
        return _muon_groups

    def options(self) -> Mapping[str, object]:
        opts = {name: value for name, value in super().options().items() if name != "state_dtype"}
        return {**opts, **_moment_dtypes(self.state_dtype)}

    def spares(self) -> bool:
        """It decays every parameter it updates, as Moonlight does, unless a run masks its matrices' decay
        (`masked_by`)."""
        return False

    def masked_by(self) -> str | None:
        """Its matrices' decay takes a mask by `weight_decay_mask` (`_muon_groups`); the AdamW group decays
        every parameter it holds."""
        return "weight_decay_mask"

    def update_flops(self, params) -> float:
        """One update's Newton-Schulz products over each matrix it orthogonalizes (`muon_update_flops`), at
        the iterations its coefficients hold (a schedule's rows)."""
        table = _coefficients(self.ns_coeffs, self.ns_steps)
        steps = self.ns_steps if table.ndim == 1 else table.shape[0]
        return muon_update_flops(params, steps, None if self.per_head is None else dict(self.per_head))


@dataclasses.dataclass(frozen=True)
class MuonClip(Muon):
    """`Muon` chained with the QK-Clip that follows its update (`scale_by_qk_clip`), Kimi K2's."""

    qk_clip_threshold: float = 100.0
    STACKED: ClassVar[bool] = True

    def factory(self) -> Callable[..., optax.GradientTransformation]:
        return _muonclip_groups


@dataclasses.dataclass(frozen=True)
class LaProp(OptimizerSpec):
    """DreamerV3's optimizer (`laprop`): the update clipped adaptively to `agc` of each parameter's norm,
    LaProp's direction of it."""

    STACKED: ClassVar[bool] = True

    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-20
    agc: float = 0.3

    def factory(self) -> Callable[..., optax.GradientTransformation]:
        return laprop


@dataclasses.dataclass(frozen=True)
class GaussNewton(OptimizerSpec):
    """Gauss-Newton's update, damped as Levenberg-Marquardt's by `damping` (`dew.gauss_newton`), one solve
    over every parameter, its direction capped at the config's `clip`; its own rate the whole step."""

    damping: float = 0.0
    clip: float | None = None
    """The cap of its direction's norm, None for none; a config's `clip` caps it where set."""

    OWN_RATE: ClassVar[float] = 1.0
    STACKED: ClassVar[bool] = False

    def factory(self) -> Callable[..., optax.GradientTransformation]:
        return gauss_newton


@dataclasses.dataclass(frozen=True)
class Optax(OptimizerSpec):
    """Any Optax optimizer factory by its import path, `optax:sgd` or `optax:adafactor`, built as
    `factory(learning_rate, **settings)`, so an experiment on an Optax transformation records the same
    optimizer it ran; the decay spares biases and norm scales for a factory that takes a `mask`."""

    path: str = "optax:sgd"
    settings: JsonDict = dataclasses.field(default_factory=dict)

    STACKED: ClassVar[bool] = False

    def factory(self) -> Callable[..., optax.GradientTransformation]:
        return optax_factories[self.path]

    def options(self) -> Mapping[str, object]:
        return dict(self.settings)


if TYPE_CHECKING:
    # tyro reads the runtime annotation, a subcommand per aliased optimizer, as it reads `ScheduleChoices`.
    type OptimizerChoices = OptimizerSpec
else:
    OptimizerChoices = optimizers.subcommands


optax_factories: Aliases[Callable[..., optax.GradientTransformation], optax.GradientTransformation] = Aliases(
    "Optax factory", {}, base="optax:GradientTransformation")
"""The Optax factories an `Optax` spec names by import path, each declared to return a gradient transformation
before it is called, as every import path a record names is (`dew.registry.Aliases`)."""



def _claims(modules: Sequence[str], leaves: Sequence[str]) -> tuple[str, ...]:
    """The patterns a fresh group claims `modules` (each module's parameters) and `leaves` (each by its own
    path) by, in their order (`OptimConfig.with_fresh`)."""
    return (*(f"{glob.escape(module)}/*" for module in modules), *map(glob.escape, leaves))


_LAYERWISE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
"""The transformations `OptimConfig.build` made that read a stacked leaf as its stored layers
(`OptimConfig.stacked`): each update function's init function, each kept while its transformation is
(`layerwise`)."""


def layerwise(transformation: optax.GradientTransformation) -> bool:
    """Whether `transformation` is one an `OptimConfig` built whose every rule reads a stage-local run's
    stacked leaf as its stored layers (`OptimConfig.stacked`): a trainer given it built keeps its runs
    stage-local as given its config (`dew.training.stages.StageLocal`; row 14192: a Muon
    built before the trainer was handed it kept its layers on their own, its scan stacking its runs within
    each step, a copy of the decoder's weights a step). One it wraps, or any other, is read as
    `whole_reading` reads it."""
    try:
        # Both its functions the build's: a pair that keeps the update beside another init (`_replace`) may
        # build its state otherwise over a stacked tree (review of row 14192's fix).
        return _LAYERWISE.get(transformation.update) is transformation.init
    except TypeError:
        # An update no weak reference names (a builtin's) is none `build` made.
        return False


@dataclasses.dataclass(frozen=True)
class OptimConfig:
    """Holds the optimizer, learning-rate schedule and gradient clipping."""

    optimizer: OptimizerChoices = dataclasses.field(default_factory=AdamW)
    """The optimizer and its own settings (`OptimizerSpec`): `AdamW(b1=0.9, b2=0.95)`, `Muon(ns_steps=5)`, or
    any Optax factory, `Optax("optax:sgd", {"momentum": 0.9})`. On the command line each is a subcommand of
    its own flags: `optim.optimizer:muon --optim.optimizer.consistent-rms 0.2`."""
    lr: float | None = None
    """The learning rate: constant, or the peak of its schedule (`schedule`) where that names none; unset, the
    schedule's peak where it names one, else the optimizer's own (`OptimizerSpec.OWN_RATE`: Gauss-Newton's
    whole step, 1.0, the rest's 2.7e-4), which the config then records: `--optim.lr 3e-4`."""
    schedule: ScheduleChoices | None = None
    """How the rate moves over the run, one typed schedule per kind (`dew.optim`): cosine, power
    (lm-engine's power law with an optional linear tail), linear, one_cycle (torch's `OneCycleLR`) and
    exponential, each holding only its own fields and stepped once per `every` updates; its peak `lr`
    where it names none: `optim.schedule:cosine --optim.schedule.warmup-steps 100`. None holds `lr`."""
    decay_norms_and_biases: bool = False
    """Whether the decay applies to biases and vectors such as a norm's scale too, where the optimizer takes a
    mask (`weight_decay_mask`). Off, matrices alone decay: nanoGPT's, Megatron Core's and timm's split,
    since decaying a norm's scale or a bias toward zero regularizes nothing a matrix's decay does and shifts
    what the layer computes. On, Optax's (`mask=None`). A param group decays all it claims unless its own
    says otherwise (`ParamGroup.decay_norms_and_biases`); a run's default groups follow this."""
    decay_mask: DecayMask | None = None
    """The parameters the decay applies to where it decays norms and biases (`decay_norms_and_biases`): a
    tree of booleans by parameter name, a prefix of the parameters' tree, as Optax's decay takes its mask
    (`optax.add_decayed_weights`); None decays every parameter. An earlier run's mask among its optimizer's
    options (`dew.config.earlier`); a param group's own its group's (`ParamGroup.decay_mask`)."""
    param_groups: Annotated[tuple[ParamGroup, ...], record_argument(tuple[ParamGroup, ...])] = ()
    """Per-group learning rates, momentum schedules, weight decay and bounds; the first
    matching group wins.

    Empty runs one optimizer over every parameter. `ParamGroup.mup` is lm-engine's muP split.
    """
    clip: float = 0.0
    """Clip the gradient's global norm to this before the update; 0 clips nothing (Gauss-Newton's
    direction, which it solves itself, is capped at it instead)."""
    forced_weight_normalization: bool = False
    """Whether to renormalize every magnitude-preserving weight (`dew.nn.mp.MPConv`) after each update.

    This is EDM2's forced weight normalization, which its `edm2_unet` trains with
    (`dew.nn.mp.forced_weight_normalization`).
    """
    ema_profiles: tuple[float, ...] = ()
    """Relative standard deviations of the power-function EMAs a run keeps for post-hoc EMA.

    See `dew.optim.power_profiles`; Karras et al. use (0.05, 0.10). Every
    checkpoint save snapshots these averages, and `Checkpoints.posthoc_ema` builds
    an average with any other relative standard deviation from the snapshots.
    Empty keeps none.
    """

    @property
    def rate(self) -> float | ScheduleBase:
        """Its learning rate: its schedule, climbing to `lr` where it names no peak of its own (`Peaked`),
        or its constant rate. Each holds the rate it is given alone, so a run that moves `lr` after it is
        made (`RunConfig.override`, a sweep) moves the schedule's peak with it."""
        if self.schedule is not None:
            return self._peaked(self.schedule)
        assert self.lr is not None, "a config resolves its rate as it is made"
        return self.lr

    def _peaked(self, schedule: ScheduleBase) -> ScheduleBase:
        """`schedule` climbing to the config's peak where it is a `Peaked` one that names none: `lr`, or the
        peak its own schedule names where `lr` is unset, read here, written into neither record."""
        peak = self.lr if self.lr is not None else (
            self.schedule.peak_value if isinstance(self.schedule, Peaked) else None)
        if isinstance(schedule, Peaked) and schedule.peak_value is None and peak is not None:
            return dataclasses.replace(schedule, peak_value=peak)
        return schedule

    def _rated(self, group: ParamGroup) -> float | ScheduleBase:
        """`group`'s rate: its own schedule, climbing to `lr` where it names no peak, or the config's."""
        return self.rate if group.schedule is None else self._peaked(group.schedule)

    def __post_init__(self):
        _checked_decay_mask(self.decay_mask, not self.decay_norms_and_biases and self.optimizer.spares(),
                            "the optimizer")
        if self.decay_mask is not None and self.param_groups:
            raise ValueError("decay_mask masks an ungrouped optimizer's decay; a param group states its own "
                             "(ParamGroup.decay_mask)")
        capped = isinstance(self.optimizer, GaussNewton) and self.optimizer.clip is not None
        if capped and self.clip > 0:
            raise ValueError(f"Gauss-Newton's direction is capped once: at its own clip "
                             f"({self.optimizer}) or the config's clip ({self.clip}), not both")
        named = self.schedule.peak_value if isinstance(self.schedule, Peaked) else None
        if self.lr is not None and named is not None and named != self.lr:
            raise ValueError(f"the rate is named twice, lr {self.lr} and its schedule's peak_value {named}: "
                             "name one")
        if self.schedule is not None and not isinstance(self.schedule, Peaked):
            if self.lr is not None:
                raise ValueError(f"{type(self.schedule).__name__} holds its rates in its own fields, which "
                                 f"lr {self.lr} is none of")
        elif self.lr is not None and named is not None and isinstance(self.schedule, Peaked):
            # Named twice alike, held once: as `lr`, which the schedule then climbs to.
            object.__setattr__(self, 'schedule', dataclasses.replace(self.schedule, peak_value=None))
        elif self.lr is None and named is None:
            # Unset, the rate is the optimizer's own, recorded as the config's.
            object.__setattr__(self, 'lr', self.optimizer.OWN_RATE)

    def schedules(self) -> list[tuple[str, ScheduleBase]]:
        """The schedules its solvers run, by where the config holds them: its learning rate's, or each
        param group's rate (`_rated`, the config's own where the group names none) and b1."""
        held: list[tuple[str, object]] = [] if self.param_groups else [("schedule", self.rate)]
        for group in self.param_groups:
            rate = "schedule" if group.schedule is None else f"param_groups.{group.name}.schedule"
            held += [(rate, self._rated(group)), (f"param_groups.{group.name}.b1", group.b1)]
        return [(name, schedule) for name, schedule in held if isinstance(schedule, ScheduleBase)]

    def reads_progress(self) -> bool:
        """Whether a run that counts no updates ahead (one bounded in examples) hands its optimizer its
        progress: a schedule of its whose horizon is the run's (`ScheduleBase.run_relative`)."""
        return any(schedule.run_relative() for _, schedule in self.schedules())

    def warmups(self, steps: int | None, clocked: bool = False) -> dict[str, int | str | float]:
        """Each of its schedules' warmup in that schedule's own steps over a run of `steps` updates,
        its share of the run resolved (`ScheduleBase.warmup`), by where the config holds it, as a
        run's plan records it; a schedule with no warmup of steps is not among them. A `clocked` run
        counts no updates ahead, so a warmup over the run's progress is recorded as written, its share
        of the examples the run consumes (`ScheduleBase.progressed`)."""
        warmups: dict[str, int | str | float] = {}
        for name, schedule in self.schedules():
            if clocked and schedule.run_relative():
                written = schedule.written_warmup()
                if written:
                    warmups[name] = written
                continue
            warmup = schedule.warmup(None if steps is None else steps // schedule.every)
            if warmup is not None:
                warmups[name] = warmup
        return warmups

    def groups(self, params) -> dict[str, str] | None:
        """Where this optimizer's split sends each of `params` and why (`muon_partition`), for the
        optimizers that split by Muon's rule ('muon', 'muonclip'); None for one that splits none. Read
        under the axes the modules declare, as its state is initialized."""
        return muon_partition(params) if isinstance(self.optimizer, Muon) else None

    def build(self, steps: int | None, clocked: bool = False, stated: bool = False
              ) -> optax.GradientTransformation:
        """Build the optimizer this config describes, with its schedule, parameter groups and clipping.

        `steps` is the run's length in updates, which the schedule decays over unless the
        config names its own end; a `clocked` run counts none ahead (it is bounded in examples), and a
        schedule whose horizon is the run's reads its progress, which each update is handed
        (`scheduled_solver`). With `param_groups`, one optimizer runs per group under
        `optax.multi_transform`, each on its own schedule (the config's when it names
        none) times its multiplier, with its own weight decay, `b1` schedule and bounds
        (`ParamGroup.solver`); the global-norm clip still reads every gradient
        together, before the groups split them. Each solver holds its rate's
        fields in its state (`dew.optim_schedules.scheduled_solver`), so runs at
        rates of one schedule's timings compile one step. A `stated` build's
        solvers hold no step horizons in a fresh state, which the run sets on
        every state it steps (`horizons`, `with_horizons`).
        """
        make, opts = self.optimizer.factory(), dict(self.optimizer.options())
        # Gauss-Newton solves its own direction, which it caps at `clip` (the gradient it is handed
        # it never reads): one solve over every parameter, each param group's rate its leaves of it.
        solved = None
        if isinstance(self.optimizer, GaussNewton) and self.clip > 0:
            opts['clip'] = self.clip
        if isinstance(self.optimizer, GaussNewton) and self.param_groups:
            damping, clip = opts.pop('damping', 0.0), opts.pop('clip', None)
            if not isinstance(damping, int | float) or not (clip is None or isinstance(clip, int | float)):
                raise ValueError(f"Gauss-Newton's damping and clip are numbers, got {damping!r} and {clip!r}")
            solved = solved_directions(float(damping), None if clip is None else float(clip))
            make = _rate_only
        if self.param_groups:
            names = [group.name for group in self.param_groups]
            if len(set(names)) != len(names):
                raise ValueError(f"param group names repeat: {names}")
            claiming = [group.name for group in self.param_groups if group.fresh]
            if claiming:
                raise ValueError(f"param groups {claiming} claim the modules a run draws fresh, which the "
                                 f"run names (`OptimConfig.with_fresh`) before it builds their optimizer")
            solvers = {}
            for group in self.param_groups:
                decay = {} if group.weight_decay is None else {'weight_decay': group.weight_decay}
                grouped = {**opts, **decay}
                spares = not group.decay_norms_and_biases and self.optimizer.spares()
                masked = ({'mask': weight_decay_mask} if spares
                          else _decay_masked(group.decay_mask, self.optimizer))
                solvers[group.name] = group.solver(make, self._rated(group), steps, {**grouped, **masked},
                                                   clocked=clocked, stated=stated)
            solver = optax.multi_transform(solvers, param_labels(self.param_groups))
            if solved is not None:
                solver = optax.chain(solved, solver)
        else:
            if not self.decay_norms_and_biases and self.optimizer.spares():
                opts['mask'] = weight_decay_mask
            else:
                opts.update(_decay_masked(self.decay_mask, self.optimizer))
            solver = scheduled_solver(make, self.rate, steps, opts, clocked=clocked, stated=stated)

        if self.clip > 0:
            solver = optax.chain(optax.clip_by_global_norm(self.clip), solver)
        if self.forced_weight_normalization:
            from dew.nn.mp import forced_weight_normalization

            solver = optax.chain(solver, forced_weight_normalization())
        if self.ema_profiles:
            solver = power_profiles(solver, self.ema_profiles)
        if self.stacked():
            _LAYERWISE[solver.update] = solver.init
        return solver

    def update_flops(self, params) -> float | None:
        """One update's analytic matrix work over `params` beyond the model's, the FLOPs a run reports as
        `train/update_flops` beside the model's `train/flops`: Muon's Newton-Schulz products over each matrix
        it orthogonalizes (`muon_update_flops`), at the iterations its coefficients hold (a schedule's rows);
        None for any other optimizer, whose update multiplies no matrices."""
        return self.optimizer.update_flops(params) if isinstance(self.optimizer, Muon) else None

    def fresh_groups(self) -> tuple[ParamGroup, ...]:
        """The groups a run takes that draws modules fresh beside a loaded base: its own where one claims them
        (`ParamGroup.fresh`); else a group of them at `FRESH_LEARNING_RATE` at the peak of this config's
        schedule, on its shape (its rate times their quotient), or at its own where that is higher, sparing
        what the ungrouped decay spares (`ParamGroup.decay_norms_and_biases`). Where the run names none, every
        other parameter is a base group at its own rate; where it names some, the fresh group stands ahead of
        its first catch-all (a pattern of `*`), so a fresh module or leaf no group before that names takes the
        fresh rate, and one a named group claims ahead of it that group's. A base fine-tunes at a rate a fresh
        module barely moves at: a decision run whose groups named none fresh trained its cross-attention gates
        to 3e-4 in 1,063 steps at 5e-6, learning nothing, and to 3e-2 at the fresh rate (row 5246)."""
        named = self.param_groups
        if any(group.fresh for group in named):
            return named
        rate = self.rate
        peak = rate.peak() if isinstance(rate, ScheduleBase) else rate
        multiplier = max(1.0, FRESH_LEARNING_RATE / peak) if peak > 0 else 1.0
        taken = {group.name for group in named}
        names = itertools.chain(("fresh",), (f"fresh{index}" for index in itertools.count(1)))
        name = next(name for name in names if name not in taken)
        # The fresh group decays as the run's ungrouped optimizer would, its mask among it; an optimizer that
        # spares nothing (Muon) spares none of a group's either.
        decayed = self.decay_norms_and_biases or not self.optimizer.spares()
        fresh = ParamGroup(name, fresh=True, learning_rate_multiplier=multiplier,
                           decay_norms_and_biases=decayed, decay_mask=self.decay_mask)
        if not named:
            return fresh, ParamGroup("base", ("*",), decay_norms_and_biases=decayed,
                                     decay_mask=self.decay_mask)
        at = next((index for index, group in enumerate(named) if "*" in group.patterns), len(named))
        return (*named[:at], fresh, *named[at:])

    def claiming(self, modules: Sequence[str], leaves: Sequence[str] = ()) -> OptimConfig:
        """This config as a run that draws `modules` and `leaves` fresh beside a loaded base trains in it
        (`dew.objectives.Objective.fresh_trained`): its groups with the fresh group among them
        (`fresh_groups`) claiming those parameters (`with_fresh`), or as it is where it draws none, a group
        that claims them refused. The one place a run's groups take what it draws fresh, which a `Trainer`
        given this config and a configured run's record (`dew.config.RunConfig.grouped`) both read; a
        config that has taken them (a group leading with their patterns) is as it is."""
        return self._claiming(_claims(modules, leaves))

    def resuming(self, recorded: Sequence[ParamGroup]) -> OptimConfig:
        """This config as a run resuming its own step trains in it where its resumed objective draws nothing
        fresh beside a loaded base (a decision run resumed from its own step's declaration holds its head and
        the leaves its loop drew), `recorded` the groups its record holds: its groups claiming what its start
        drew as its start claimed it (`claiming`), the claims the record holds. Those are the patterns the
        record holds ahead of each claiming group's own (`ParamGroup.fresh`; none where its start drew
        nothing), each group at its place under its name; or else those of the one group its start added for
        them (`fresh_groups`) ahead of its first catch-all, where the start adds it now as the record holds
        it, its rate and decay as well: an explicit group of the start's that the run no longer names is
        another recipe. Its groups as they are where the record holds no such claims, which the resume then
        refuses as another partition (`dew.config.partitioned`)."""
        named = self.param_groups
        claiming = [index for index, group in enumerate(named) if group.fresh]
        if not claiming:
            at = next((index for index, group in enumerate(named) if "*" in group.patterns), len(named))
            if len(recorded) != len(named) + 1 or not recorded[at].patterns:
                return self
            # Added where none of its groups already leads with them (`_claiming`), as its start added it.
            claimed = self._claiming(recorded[at].patterns)
            added = len(claimed.param_groups) == len(recorded)
            return claimed if added and claimed.param_groups[at] == recorded[at] else self
        if len(recorded) != len(named):
            return self
        claims: set[tuple[str, ...]] = set()
        for index in claiming:
            own, held = named[index].patterns, recorded[index]
            cut = len(held.patterns) - len(own)
            if held.name != named[index].name or cut < 0 or held.patterns[cut:] != own:
                return self
            claims.add(held.patterns[:cut])
        return self._claiming(claims.pop()) if len(claims) == 1 else self

    def _claiming(self, claims: tuple[str, ...]) -> OptimConfig:
        """`claiming` by the patterns that claim what the run draws fresh (`_claims`)."""
        if claims and any(not group.fresh and group.patterns[:len(claims)] == claims
                          for group in self.param_groups):
            return self
        groups = self.fresh_groups() if claims else self.param_groups
        # An ungrouped decay's mask moves into the groups it is now (`fresh_groups`).
        masked = None if claims else self.decay_mask
        return dataclasses.replace(self, param_groups=groups, decay_mask=masked)._with_claims(claims)

    def with_fresh(self, modules: Sequence[str], leaves: Sequence[str] = ()) -> OptimConfig:
        """This config with each group that claims the fresh modules (`ParamGroup.fresh`) matching the
        parameters of `modules`, each a module's path under `params` as a parameter's name begins
        (`parameter_name`), and the parameters `leaves` names by their own, a loaded module's that its run
        drew fresh (`Pretrained.with_model`), ahead of its own patterns: the groups a run records and trains
        in, what it drew fresh beside a loaded base (`Objective.fresh_modules`). Refused where such a group
        then matches nothing, in a run that draws nothing fresh."""
        return self._with_claims(_claims(modules, leaves))

    def _with_claims(self, claimed: tuple[str, ...]) -> OptimConfig:
        """`with_fresh` by the patterns that claim what the run draws fresh (`_claims`)."""
        groups = []
        for group in self.param_groups:
            if group.fresh:
                if not claimed and not group.patterns:
                    raise ValueError(f"param group {group.name!r} claims the modules its run draws fresh "
                                     f"beside a loaded base, and it draws none")
                group = dataclasses.replace(group, patterns=(*claimed, *group.patterns), fresh=False)
            groups.append(group)
        return dataclasses.replace(self, param_groups=tuple(groups))

    def rates(self) -> dict[str | None, dict[str, float]]:
        """The rate fields each of `build`'s solvers holds in its state
        (`dew.optim_schedules.scheduled_solver`), by param group, or under None
        for the one solver of a config without groups. A resumed run sets
        them over its checkpoint's (`with_rates`), so the configured
        rate is the one it steps at."""
        return {group: rates_of(rate, multiplier)
                for group, (rate, multiplier) in self.grouped_rates().items()}

    def grouped_rates(self) -> dict[str | None, tuple[float | ScheduleBase, float]]:
        """Each of `build`'s solvers' rate and its multiplier, by param group, or under None for the one
        solver of a config without groups: the config's rate, or a group's own schedule
        (`_rated`), and the group's `learning_rate_multiplier`."""
        if not self.param_groups:
            return {None: (self.rate, 1.0)}
        return {group.name: (self._rated(group), group.learning_rate_multiplier)
                for group in self.param_groups}

    def horizons(self, steps: int | None, clocked: bool = False) -> dict[str | None, dict[str, int | float]]:
        """The step horizons each of `build`'s solvers holds in its state (`RateState.horizons`), over a
        run of `steps` updates, by param group as `rates`: a `stated` build's, which a run sets on every
        state it steps (`with_horizons`); none of a constant or of a schedule over a `clocked` run's
        progress."""
        def of(rate: float | ScheduleBase) -> dict[str, int | float]:
            if not isinstance(rate, ScheduleBase) or (clocked and rate.run_relative()):
                return {}
            return rate.horizons(steps)
        return {group: of(rate) for group, (rate, _) in self.grouped_rates().items()}

    def bounds(self) -> dict[str, tuple[float, float]]:
        """Each bounded param group's `[lower, upper]`, by name, which its clamp holds in its state
        (`BoundsState`). A resumed run sets them over its checkpoint's (`with_bounds`), so the configured
        interval is the one it clamps to."""
        return {group.name: group.bounds for group in self.param_groups if group.bounds is not None}

    def stacked(self) -> bool:
        """Whether this config's one rule reads a stage-local run's stacked leaf as its stored layers
        (`OptimizerSpec.STACKED`): no groups, whose patterns may label a stack's layers apart (train 1504's
        F1), and no decay mask bound to parameter names (`decay_mask`, a mapping), each of which only the
        whole tree answers (`whole_reading`). A trainer handed the config and one handed its build alike
        keep a run stage-local by it (`layerwise`; train 1519's P-F5: a config handed unbuilt was trusted
        with its groups)."""
        return self.optimizer.STACKED and not self.param_groups and not isinstance(self.decay_mask, Mapping)


__all__ = [
    "NEWTON_SCHULZ",
    "Adam",
    "AdamW",
    "BoundsState",
    "Cosine",
    "DeltaState",
    "Exponential",
    "GaussNewton",
    "LaProp",
    "Lamb",
    "Linear",
    "M3GivenState",
    "M3State",
    "Muon",
    "MuonClip",
    "OneCycle",
    "Optax",
    "OptimConfig",
    "OptimizerSpec",
    "ParamGroup",
    "Power",
    "PowerProfilesState",
    "PowerTail",
    "QKClipState",
    "ScheduleSpec",
    "delta_gradient_descent",
    "laprop",
    "scale_by_m3",
    "scale_by_trust_ratio",
    "stepped",
]
