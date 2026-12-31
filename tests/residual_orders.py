"""Exact rounding draws of a Dew model: the units of its residual stream permuted.

Every matmul that reads or writes the residual stream sums over its units, and
every norm averages over them, so reordering the units, consistently in every
parameter that holds the residual width, changes the order of those sums and
nothing else. In exact arithmetic the model computes the same function; in
fp32 it rounds differently. A run under each of K orders is one rounding draw
of the same computation (tests/reference_error.py's K-order rule).

The residual axes are the ones a module declares 'embed' where it draws them
(dew.nn.sharding: the boxes a draw carries, or the run's table in context)
and, among undeclared parameters, only those named here: the residual
stream's norms' scales and biases (RESIDUAL_NORMS, the last axis), Kimi K3's depth-attention scales and
queries (DEPTH_ATTENTION, [width] and [width, 1]), and Gemma 3n's AltUp:
its corrected output's scale [width] and the square maps its copies enter
and leave by (ALTUP_SQUARE, both axes). No
parameter is taken for a residual one by its size: a head's or a
convolution's width can equal the residual's (Kimi Delta Attention's 2 heads
of 16 in a 32-wide model), and permuting it would break the symmetry.
Composite axes repeat the same order within each residual stream: Engram's
declared embed axis and mHC's flattened stream inputs. The fixture tool that
draws the orders evaluates the float64 truth under them and holds it to the
identity's within float64 rounding, as tests/test_architectures.py holds
each language cell's.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np

from dew.batch import unboxed
from dew.nn.sharding import boxed, boxed_axes, current_boxes, declared_axes, parameter_path

# mHC's small mappings stay replicated; a production 'embed' declaration
# would change their placement. Their columns concatenate residual streams.
COMPOSITE_RESIDUAL_AXES = {("attn_hc", "fn"): 1, ("ffn_hc", "fn"): 1, ("hc_head", "hc_fn"): 1}

RESIDUAL_NORMS = frozenset({
    "input_layernorm", "post_attention_layernorm", "attention_output_norm", "mlp_output_norm",
    "post_per_layer_input_norm", "embedding_layernorm", "head_norm", "enorm", "hnorm",
    "final_norm", "router_norm", "post_laurel_norm", "experts_input_norm", "mlp_branch_norm",
    "experts_output_norm"})
"""The norms over the residual stream a Dew decoder names (backbones/decoder_block.py,
causal_transformer.py; an MTP head's `final_norm`), beside the final `norm` outside every layer;
a mixer's own `norm` (Mamba-2's, a gated delta rule's) and the query and key norms are over
other widths. AltUp's `router_norm` norms the active copy, and LAuReL's `post_laurel_norm` its
output, both over the residual; Gemma 4's mixture norms its experts' input, its dense branch's
output and its experts' output (gemma4_moe.py), each residual-wide."""

ALTUP_SQUARE = re.compile(r"altup_(unembed_)?projections_\d+")
"""Gemma 3n's maps by which AltUp's copies past the first enter and leave the residual
(causal_transformer.py `altup_projections`, `altup_unembed_projections`): [width, width], both
axes the residual's."""

LAYER = re.compile(r"layers(_\d+)?")
"""A decoder layer's module, under which a `norm` is a mixer's own, not the final norm."""

DEPTH_ATTENTION = frozenset({"attention_res", "mlp_res", "output_res"})
"""Kimi K3's depth-attention modules (attention_residuals.py `DepthAttention`): a `scale` [width]
and a query `kernel` [width, 1]."""


def _residual_axes(path, leaf, width: int) -> tuple[int, ...]:
    """The axes of a parameter that hold the residual stream's units, none for one that holds none."""
    names = parameter_path(path)
    axes = declared_axes(path, leaf.ndim)
    if axes is None:
        if names[-2:] in COMPOSITE_RESIDUAL_AXES:
            return (COMPOSITE_RESIDUAL_AXES[names[-2:]],)
        module, name = names[-2:] if len(names) > 1 else ("", names[-1])
        final = module == "norm" and not any(LAYER.fullmatch(outer) for outer in names[:-2])
        if name in ("scale", "bias") and (module in RESIDUAL_NORMS or final):
            found = (leaf.ndim - 1,)
        elif module in DEPTH_ATTENTION and name in ("scale", "kernel"):
            found = (leaf.ndim - (1 if name == "scale" else 2),)
        elif module == "altup" and name == "correct_output_scale":
            found = (leaf.ndim - 1,)
        elif ALTUP_SQUARE.fullmatch(module) and name == "kernel":
            found = (0, 1)
        else:
            return ()
        if any(leaf.shape[axis] != width for axis in found):
            raise ValueError(f"{'/'.join(names)} is named a residual parameter but its axes {found} are "
                             f"{[leaf.shape[axis] for axis in found]} wide, the residual {width}")
        return found
    if "embed" not in axes or leaf.shape[axes.index("embed")] % width:
        return ()
    return (axes.index("embed"),)


def _axes_of(variables, axes):
    """The context in which `declared_axes` reads `variables`' axes: the boxes a draw carries, beside the
    table of a run's plain tree (`axes`, `Objective.parameter_axes`) or the one a caller holds (`boxed`)."""
    return boxed({**current_boxes(), **(axes or {}), **boxed_axes(variables)})


def model_axes(model, *inputs):
    """The axes `model` draws each parameter in (`boxed_axes` of its init traced for shapes alone, over
    `inputs`, a decoder's two tokens by default): the table of a plain tree of it, a loaded or unboxed
    one, for `residual_width` and `permuted`."""
    tokens = (jnp.zeros((1, 2), jnp.int32),)
    return boxed_axes(jax.eval_shape(model.init, jax.random.key(0), *(inputs or tokens)))


def residual_width(variables, axes=None) -> int:
    """The residual stream's width: the 'embed' side of the token embedding
    table. A wrapper's vision tower declares its own, which is not this one
    unless the widths happen to agree; a text-only run never reads it."""
    with _axes_of(variables, axes):
        (width,) = {leaf.shape[1] for path, leaf in jax.tree_util.tree_flatten_with_path(
            unboxed(variables)["params"])[0] if declared_axes(path, leaf.ndim) == ("vocab", "embed")}
    return width


def residual_axes(variables, width: int, axes=None):
    """The axes of each parameter of `variables` that hold the residual stream's `width` units, a tree like
    its params, read once for a tree `moved` reorders many times. A plain tree's axes are the run's `axes`
    (`Objective.parameter_axes`) or the table a caller holds."""
    with _axes_of(variables, axes):
        return jax.tree_util.tree_map_with_path(
            lambda path, leaf: _residual_axes(path, leaf, width), unboxed(variables)["params"])


def moved(params, order: np.ndarray, held):
    """`params` with the residual stream's units in `order` (a host array, or one a program is handed), over
    each parameter's own axes in `held` (`residual_axes`), each leaf where it is: a device array reordered on
    its device, a host array on the host."""
    width = len(order)

    def reorder(leaf, residual: tuple[int, ...]):
        # A device array's indices made beside it, so an order a program is handed reorders it too.
        xp = jnp if isinstance(leaf, jax.Array) else np
        for axis in residual:
            grouped = (xp.arange(leaf.shape[axis] // width)[:, None] * width + xp.asarray(order)).reshape(-1)
            leaf = xp.take(xp.asarray(leaf), grouped, axis=axis)
        return leaf

    return jax.tree.map(reorder, params, held)


def permuted(variables, order: np.ndarray, axes=None):
    """`variables` with the residual stream's units in `order` (`moved`), their axes read for this call
    (`residual_axes`)."""
    plain = unboxed(variables)
    return {**plain, "params": moved(plain["params"], order, residual_axes(variables, len(order), axes))}


def _grouped(rng, width: int, group: int) -> np.ndarray:
    """One order of `width` units by `rng`, uniform over those that move whole groups of `group`
    consecutive units and permute within each."""
    if group < 1 or width % group:
        raise ValueError(f"an order moves groups of {group} whole, which {width} units do not divide into")
    blocks = rng.permutation(width // group)
    return np.concatenate([block * group + rng.permutation(group) for block in blocks])


def order(width: int, seed: int, group: int = 1) -> np.ndarray:
    """One order of `width` units drawn by `seed`, each seed its own draw of the law `orders` draws
    from (`_grouped`): check 1's draw over an orbit (`orbit`), its seeds declared and sized as any
    site's (`seeds_for`)."""
    return _grouped(np.random.default_rng([0x0BB17, width, group, seed]), width, group)


def orbit(variables, *rest, group: int = 1, axes=None):
    """Check 1's draw over the residual orbit of `variables` (`assert_as_exact`'s `draw`): seed s gives
    `variables` with the residual stream in `order(width, s, group)`, and the rest of the arguments as
    they are; a plain tree's axes are `axes` (`model_axes`).
    The truth of each draw is the reference's own float64 run on it, so nothing is permuted back."""
    width = residual_width(variables, axes)

    def draw(seed):
        return (permuted(variables, order(width, seed, group), axes), *rest)

    return draw


def orders(width: int, count: int, seed: int, group: int = 1) -> np.ndarray:
    """`count` orders of `width` units, the first the identity. With `group`,
    each order moves whole groups of that many consecutive units and permutes
    within each, so a checkpoint quantized in groups along the residual
    (MXFP4's 32) requantizes to the same codes in the new order."""
    rng = np.random.default_rng(seed)
    return np.stack([np.arange(width), *(_grouped(rng, width, group) for _ in range(count - 1))])
