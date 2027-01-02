"""The feed-forward every family builds: `GatedMLP`, two maps with an
activation between or three with a gate, which owns its maps' names,
placement, remat names, activation rounding and work count."""

import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.linen.dtypes import promote_dtype
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.mesh import TENSOR_AXIS
from dew.nn.dense import Dense, _promoted_read, holds_group
from dew.nn.dropout import Dropout
from dew.nn.residuals import Residual, chain_names, gate_up_apart

from .activations import (
    UNGATED,
    XIELU,
    Activation,
    GatedActivation,
    Situ,
    Xielu,
    gated_hook,
    gated_product,
    packed_gated_product,
    swiglu_clamped,
    ungated_activation,
)
from .blocks import normal_kernel
from .flops import projection_flops
from .gated_mlp import gated_mlp, named_gated_product, separate_activation
from .joined import apart, plain_denses, projections_of, side_by_side, squared_dense
from .kernels import fused_gemm
from .kernels.generation import INHERENT, Choice, kernel_named
from .kernels.projections import planned_chain
from .kernels.selection import Refusal, selected
from .ngpt import NGPT, normed_hidden
from .norms import RmsRead
from .precision import at_least_fp32, float32_dot_general, fp32_sum, scaled, sqrt_or_zero
from .protocols import ProjectionGroup
from .sharding import MLP_HIDDEN, LogicalAxes, constrain

PACKED_HIDDEN = (*MLP_HIDDEN[:-1], None, MLP_HIDDEN[-1])
"""The gate and up projections' `[..., 2, H]` output: the pair whole, the hidden width as `MLP_HIDDEN`'s."""



def gaussian_topk(x, sparsity: float):
    """Zero all but the top `1 - sparsity` fraction of each row, assuming the row is Gaussian.

    The cutoff is the row's mean plus `norm.ppf(sparsity)` times its
    population standard deviation (`gaussian_cutoff`), and a value above the
    cutoff is kept as its distance above it; the rest are the relu of their
    distance, zero or, where the row holds a NaN, NaN, as relu propagates it.
    """
    cutoff = gaussian_cutoff(x, sparsity)
    distance = x - cutoff
    return jnp.where(x > cutoff, distance, nn.relu(distance))


def gaussian_cutoff(x, sparsity: float):
    """The cutoff of `gaussian_topk` for each row of `x`, `[..., 1]`: the row's mean plus
    `norm.ppf(sparsity)` times its population standard deviation. The quantile is formed as the
    reference's icdf of a float32 tensor forms it, erfinv(2 p - 1) sqrt(2), each step in fp32, or in
    the row's own dtype where that is wider (`at_least_fp32`). `sparsity` must be within (0, 1)."""
    import scipy.special

    # modeling_gemma3n.py, Gemma3nTextMLP._gaussian_topk. The erfinv is taken on
    # the host in float64 and rounded once: jax's fp32 erfinv lands two ulps from
    # torch's at 0.95, a cutoff the reference never computes. Python's default
    # float width is never used, since x64 would move a float32 model's cutoff.
    if not 0 < sparsity < 1:
        raise ValueError(
            f"activation sparsity is the fraction of gate activations dropped, "
            f"within (0, 1), got {sparsity}")
    wide = np.dtype(at_least_fp32(x.dtype)).type
    argument = wide(2) * wide(sparsity) - wide(1)
    # SciPy's float64 erfinv over the closed [-1, 1], infinite at its ends as torch's is: a sparsity
    # whose fp32 argument rounds to an end takes an infinite cutoff, as the reference's gate does.
    quantile = wide(scipy.special.erfinv(float(argument)))
    multiplier = jnp.asarray(quantile * wide(math.sqrt(2)), x.dtype)
    def mean_of(values):
        """`values`' mean over the row, summed in at least fp32 and divided there, as `jnp.mean` does."""
        total = fp32_sum(values.astype(wide), (values.ndim - 1,))[..., None]
        return (total / values.shape[-1]).astype(x.dtype)

    mean = mean_of(x)
    # A constant row (a padded row of zeros) has deviation zero, which takes a
    # zero gradient, as torch's std backward gives it.
    std = sqrt_or_zero(mean_of(jnp.square(x - mean)))
    return mean + std * multiplier


MLP_AXES: dict[str, LogicalAxes] = {
    "gate_proj": ("embed", "mlp"),
    "up_proj": ("embed", "mlp"),
    # The packed kernel's columns are both halves' hidden widths: a tensor axis splits them flat,
    # which the product's [..., 2, H] (`PACKED_HIDDEN`) redistributes.
    "gate_up_proj": ("embed", "mlp"),
    "down_proj": ("mlp", "embed"),
}
"""The logical axes of a feed-forward's projections, by name, as `GatedMLP` declares them where it makes
them; a projection of another name (an ungated MLP's own `names`) declares none."""


class GatedMLP(nn.Module):
    """Computes the gated feed-forward down_proj(act(gate_proj(x)) * up_proj(x)).

    `activation` picks act: swiglu is silu, geglu is the tanh approximation of
    gelu (HF's gelu_pytorch_tanh), and geglu_exact is the erf form (HF's gelu).
    A `Situ` is Kimi K3's SiTU, which transforms both halves
    (`dew.nn.activations.gated_product`). The `UNGATED` activations, by name, or an
    activation function (`dew.nn.activations`) build the ungated MLP with two
    projections.

    `activation_sparsity` is Gemma 3n's gaussian top-k on the gate
    (`gaussian_topk`). `swiglu_limit` is the clamp that
    GLM-5.3-Flash and DeepSeek V4 apply before the activation: the gate is
    capped from above, and the up projection on both sides. Both need a gated
    activation. `packed` keeps the gate and up projections in one
    `gate_up_proj` from init on, as DeepSeek-V4.1's vision tower stores them,
    in `packed_order` (diffusers' GEGLU stores the up projection first), and
    `linear` is the projections' module (Gemma 4's vision tower clips
    theirs). Where the generation's kernel row measured it faster
    ('gate_up': 'joined'), separate gate and up projections run as one GEMM
    over their kernels joined per call (`dew.nn.joined`). The product reads a
    packed or joined output in place (`packed_gated_product`). `dropout_rate`
    drops the activated hidden units before the down projection while
    training, as T5's `T5DenseActDense` does.

    The ungated MLP may read another width than it writes (`in_features`, which
    the count reads), apply its activation after the down projection too
    (`activation_after`, a diffusion time embedding's or a vision adapter's),
    and store its two projections under the names its checkpoint uses
    (`names`, up then down).
    """
    hidden_features: int
    out_features: int
    activation: GatedActivation | Activation = 'swiglu'
    use_bias: bool = False
    """Whether its projections add a bias: none by default, as Llama's and most published gated
    feed-forwards (`mlp_bias: false`), where Flax's Dense adds one."""
    activation_sparsity: float = 0.0
    swiglu_limit: float | None = None
    init_std: float | None = None  # gate/up normal std; None: lecun normal
    output_init_std: float | None = None  # down normal std; None follows init_std
    packed: bool = False
    packed_order: tuple[str, str] = ('gate_proj', 'up_proj')
    linear: Callable[..., nn.Module] = functools.partial(Dense, dot_general=float32_dot_general)
    """How each projection is built: a factory of `dew.nn.dense.Dense`'s signature, which declares each
    projection's axes where it draws it (`kernel_axes`)."""
    dropout_rate: float = 0.0
    ngpt: NGPT | None = None
    """The normalized transformer's gains (`dew.nn.ngpt.NGPT`): the gate and the up projection each
    take a learned per-feature gain (`suv_gate`, `suv_up`) and the gated product is unit-normed before
    the down projection; None for none."""
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    in_features: int | None = None
    activation_after: bool = False
    names: tuple[str, str] = ('up_proj', 'down_proj')
    named_axes: tuple[tuple[str, LogicalAxes], ...] = ()
    """The logical axes of projections under names of the owner's own (`names`), beside `MLP_AXES`."""
    gate_multiplier: float = 1.0
    """A gated MLP's gate projection's output times this before the activation, and `down_multiplier`
    its down projection's output: Falcon-H1's `mlp_multipliers`, each a product rounded once to its
    operand's dtype (`dew.nn.precision.scaled`), as torch's product of a tensor and a Python float."""
    down_multiplier: float = 1.0

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """The residual-width MLP's two maps, or three with a learned gate."""
        return sum(projection_flops(lengths, *shape) for shape in self.projections().values())

    parameter_flops = model_flops

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        """The feed-forward's maps as `{name: (inputs, outputs)}`: what setup
        builds, the count reads and the packed group (`_group`) concatenates."""
        if self._gated():
            sites = {'up_proj': (self.out_features, self.hidden_features),
                     'down_proj': (self.hidden_features, self.out_features)}
            sites['gate_proj'] = sites['up_proj']
            return sites
        up, down = self.names
        width = self.out_features if self.in_features is None else self.in_features
        return {up: (width, self.hidden_features), down: (self.hidden_features, self.out_features)}

    def setup(self):
        projections = self.projections()
        dense = functools.partial(
            self.linear, use_bias=self.use_bias, dtype=self.dtype, precision=self.precision,
            **normal_kernel(self.init_std))
        axes = {**MLP_AXES, **dict(self.named_axes)}
        if self._gated():
            if self._packed():
                group = self._group()
                self.gate_up_proj = dense(sum(group.widths), name=group.packed,
                                          kernel_axes=axes.get(group.packed))
            else:
                self.gate_proj = dense(projections['gate_proj'][1], name='gate_proj',
                                       kernel_axes=axes['gate_proj'])
        elif self.activation_sparsity or self.swiglu_limit is not None or self.packed:
            raise ValueError('activation_sparsity, swiglu_limit and packed require a gated MLP')
        if self._gated() and (self.in_features is not None or self.activation_after
                              or self.names != ('up_proj', 'down_proj')):
            raise ValueError('in_features, activation_after and names shape an ungated MLP')
        if (self.gate_multiplier != 1.0 or self.down_multiplier != 1.0) and (
                not self._gated() or self.ngpt is not None):
            raise ValueError("gate_multiplier and down_multiplier scale a plain gated MLP's gate and output; "
                             "an ungated or nGPT feed-forward takes neither")
        up, down = ('up_proj', 'down_proj') if self._gated() else self.names
        if not self._packed():
            self.up_proj = dense(projections[up][1], name=up, kernel_axes=axes.get(up))
        self.down_proj = dense(projections[down][1], name=down, kernel_axes=axes.get(down),
                               **normal_kernel(self.init_std if self.output_init_std is None
                                               else self.output_init_std))
        if self.activation == XIELU:
            # A learned activation, its parameters under the reference's own name (`act_fn`).
            self.act_fn = Xielu(name='act_fn')
        if self.dropout_rate:
            # Only where it drops: two MLPs sharing one owner's scope (`joint.embedding`) hold one name.
            self.dropout = Dropout(rate=self.dropout_rate)
        if self.ngpt is not None:
            if not self._gated() or self.swiglu_limit is not None or self.activation_sparsity:
                raise ValueError("an nGPT feed-forward is a plain gated product: it takes no clamp, "
                                 "activation sparsity or ungated activation")
            # Stored at scale 1, as nGPT stores its feed-forward gains (`NGPT`).
            self.suv_gate = self.param('suv_gate', nn.initializers.ones, (self.hidden_features,), jnp.float32)
            self.suv_up = self.param('suv_up', nn.initializers.ones, (self.hidden_features,), jnp.float32)

    @property
    def reads_train(self) -> bool:
        """Whether its call takes `train` (`ReadsTrain`): it drops hidden
        units while training."""
        return bool(self.dropout_rate)

    @property
    def writes_squares(self) -> bool:
        """Whether the down projection returns its rows unchanged."""
        return (self.down_multiplier == 1.0 and not self.activation_after
                and type(self).__call__ is GatedMLP.__call__ and type(self)._down is GatedMLP._down)

    def __call__(self, x, train: bool = False, *, _squares: RmsRead | None = None):
        # Column-parallel under a tensor axis: the hidden width splits and
        # down_proj's sum returns to the residual placement in the block.
        activation = self._activation()
        axes = self._axes(x)
        project = functools.partial(self._down, squares=_squares) if _squares else self._down
        if not isinstance(activation, (str, Situ)):
            out = self._chained(x, (self.up_proj, self.down_proj), activation, train, _squares)
            if out is None:
                up = checkpoint_name(self._placed(self.up_proj(x)), Residual.UP_PROJ)
                out = project(activation(up), train, gated=False)
            return activation(out) if self.activation_after else out
        # A packed MLP holds no gate_proj apart (`_fusable`): its projections are read past that.
        # A named gate/up plan owns the two projections. Let side_by_side resolve it before a
        # recipe chain or a fused MLP can absorb both and change how their input gradients sum.
        if self._fusable() and kernel_named(Choice.GATE_UP) is None:
            projections = self.gate_proj, self.up_proj, self.down_proj
            if self.swiglu_limit is None and not separate_activation(activation):
                chained = self._chained(x, projections, gated_hook(activation), train, _squares)
                if chained is not None:
                    return scaled(chained, self.down_multiplier)
            fused = gated_mlp(x, projections, activation, limit=self.swiglu_limit,
                              squares=_squares,
                              names=(Residual.GATE_PROJ, Residual.UP_PROJ, Residual.DOWN_PROJ))
            if fused is not None:
                return fused if self.down_multiplier == 1.0 else scaled(fused, self.down_multiplier)
        # A SiTU, the clamp, the gate's top-k and nGPT's gains take the halves apart.
        # A rung placing the gate and up apart reads the halves below, each under its own name.
        if (isinstance(activation, str) and self.swiglu_limit is None and not self.activation_sparsity
                and self.ngpt is None and not gate_up_apart()):
            gate_up = self._gate_up(x)
            if gate_up is not None and self.gate_multiplier != 1.0:
                # The gate half scaled as the halves apart scale it (`scaled`), the up half as it is.
                gate_up = jnp.stack([scaled(gate_up[..., 0, :], self.gate_multiplier), gate_up[..., 1, :]],
                                    axis=-2)
            if gate_up is not None:
                # Both names on the one output: a remat policy that keeps either keeps it whole.
                if axes is not None:
                    gate_up = constrain(gate_up, PACKED_HIDDEN)
                gate_up = checkpoint_name(checkpoint_name(gate_up, Residual.GATE_PROJ), Residual.UP_PROJ)
                return project(packed_gated_product(activation, axes=axes)(gate_up), train)
        if self._packed():
            group = self._group()
            halves = dict(zip(group.members, group.split(self.gate_up_proj(x)), strict=True))
            gate, up = halves['gate_proj'], halves['up_proj']
        else:
            gate, up = self._gate_and_up(x)
        gate = checkpoint_name(self._placed(gate), Residual.GATE_PROJ)
        up = checkpoint_name(self._placed(up), Residual.UP_PROJ)
        if self.ngpt is not None:
            return project(self._ngpt_hidden(self.ngpt, gate, up, activation), train)
        gate, up = swiglu_clamped(scaled(gate, self.gate_multiplier), up, self.swiglu_limit)
        if self.activation_sparsity:
            gate = gaussian_topk(gate, self.activation_sparsity)
        return project(gated_product(activation, axes=axes)(gate, up), train)

    def _fusable(self) -> bool:
        """Whether the gated product and its three projections may run fused (`dew.nn.gated_mlp`), where the
        fused MLP's selector takes them: its projections held apart (not packed) and its
        hidden activation neither dropped, sparsified, rescaled nor nGPT's."""
        return (not self.activation_sparsity and self.ngpt is None and self.gate_multiplier == 1.0
                and not self.dropout_rate and not self._packed())

    @staticmethod
    def _axes(hidden) -> LogicalAxes | None:
        """`MLP_HIDDEN` for a token sequence's hidden activation; None for one of another rank, a
        time embedding's, an image grid's or a token's vector (an in-context memory's inner call),
        which stays where its operands put it, and whose gated product runs there."""
        return MLP_HIDDEN if hidden.ndim == len(MLP_HIDDEN) else None

    @classmethod
    def _placed(cls, hidden):
        """A token sequence's hidden activation, placed as `MLP_HIDDEN` names it; one of another
        rank is left where its operands put it (`_axes`)."""
        return hidden if cls._axes(hidden) is None else constrain(hidden, MLP_HIDDEN)

    def _ngpt_hidden(self, ngpt: NGPT, gate, up, activation):
        """nGPT's hidden activations: the gate and up projections times their gains in at least fp32,
        back in their dtype, their gated product in at least fp32, unit-normed in the activations'
        dtype (dory.py:188-194)."""
        return normed_hidden(gate, up, self.suv_gate, self.suv_up, ngpt.hidden(self.out_features),
                             gated_product(activation, axes=self._axes(gate)))

    def _chained(self, x, projections_: tuple[nn.Module, ...], activation: Callable, train: bool,
                 squares: RmsRead | None = None):
        """The MLP's output as one chain of its projections where the run's recipe takes them
        (`projections.recipe_chain`: blockwise FP8, the down projection's rows quantized in the up
        projection's epilogue; its gradients bitwise the projections apart, its value too where the
        activation computes alike in the kernel and in XLA, else within check 1 of theirs, docs/design/
        testing.md's kernel against the composition it replaces, M-NG-21b): an ungated MLP's up and down (row
        8547), or a gated one's gate, up and down, `activation` its gated product of the two (row 12689), its
        gate's and up's products named as the projections apart name them, which a remat policy saves (row
        12758). Else None, each
        projection then its own: a bias, hidden units dropped between them, a tensor axis splitting the
        hidden width (the chain reads its matrices whole), the parameters' creation, or projections not plain
        `Dense` whose kernels they hold, their products owned by no wrapper or interceptor (a LoRA's, a
        served quantized kernel's) and observed by no inspection (`joined.projections_of`), take them apart;
        so do an ungated MLP's activation not one of `UNGATED`'s (a gated one's is its gated product's: the
        chain calls it on its rows flattened and padded, which only an elementwise function keeping its dtype
        reads as the projections apart do), projections whose promoted operands are not of
        one dtype (the chain rounds once, in the rows'), nor float32 or narrower (its quantizing epilogue
        writes no float64), and projections promoting their operands otherwise than flax's `promote_dtype`
        (the chain promotes nothing). Tokens a sequence axis splits chain on each device as they lie
        (`recipe_chain`'s map). A consumer of the down projection's rows to store (`squares`) the chain
        stores none of: the stored stage's selector is told (`fused_gemm.EPILOGUE`), a call naming it
        fused refused there, the chain run otherwise."""
        if not x.size:
            return None
        elementwise = self._gated() or (isinstance(self.activation, str) and self.activation in UNGATED)
        if not (elementwise and plain_denses(projections_)
                and all(projection.promote_dtype is promote_dtype for projection in projections_)):
            return None
        found = projections_of(projections_)
        mesh = jax.sharding.get_abstract_mesh().shape
        if (self.use_bias or (self.dropout_rate and train)
                or found.intercepted or found.observed or not found.dot_general
                or mesh.get(TENSOR_AXIS, 1) > 1):
            return None
        leaves = found.leaves
        if leaves is None:
            return None
        *before, down_matrix = leaves.kernels
        names = chain_names() if len(before) == 2 else (Residual.GATE_PROJ, Residual.UP_PROJ)
        plan = planned_chain(x, before[-1], down_matrix, gate=before[0] if len(before) == 2 else None,
                             names=names)
        if plan is None:
            return None
        # The down projection promotes the hidden rows, not the original input.
        *first, down_proj = projections_
        *inputs, _ = leaves.promotions(x)
        dtype = inputs[-1][0].dtype
        if (not jnp.issubdtype(dtype, jnp.floating) or dtype.itemsize > 4
                or any(rows.dtype != dtype for rows, _, _ in inputs)
                or jnp.dtype(down_proj.dtype or jnp.result_type(dtype, down_matrix.dtype)) != dtype):
            return None
        # Each matrix its master where the chain's quantizations round it as they read it (`rounded_to`),
        # as an expert MLP's chain reads its banks (`moe._recipe_chain`), else as the layer promotes it.
        promoted = [_promoted_read(layer, x, kernel, None)
                    for layer, kernel in zip(first, before, strict=True)]
        rows = promoted[-1][0]
        promoted.append(_promoted_read(down_proj, rows, down_matrix, None))
        *firsts, down = (kernel if master is None else master for _, kernel, _, master in promoted)
        rounding = {"rounded_to": dtype} if any(read[3] is not None for read in promoted) else {}
        gate = firsts[0] if len(before) == 2 else None
        if squares:
            selected(fused_gemm.EPILOGUE, fused_gemm.StoredConsumer(form=Refusal(
                'recipe', "the run's recipe chains the down projection's rows through its quantizing "
                "epilogue, which stores no consumer", row=INHERENT)))
        out = plan(rows, firsts[-1], down, activation, out_dtype=dtype, gate=gate, **rounding)
        return checkpoint_name(out, Residual.DOWN_PROJ)

    def _down(self, hidden, train: bool, *, gated: bool = True, squares: RmsRead | None = None):
        if self.dropout_rate:
            hidden = self.dropout(hidden, deterministic=not train)
        rows = named_gated_product(hidden) if gated else hidden
        if squares and (out := squared_dense(self.down_proj, rows, Residual.DOWN_PROJ, squares)) is not None:
            return out
        out = apart(self.down_proj, rows) if squares else self.down_proj(rows)
        return scaled(checkpoint_name(out, Residual.DOWN_PROJ), self.down_multiplier)

    def _gate_up(self, x):
        """The packed projection's gate and up as one `[..., 2, H]` output, gate first, else None."""
        # The product reads the gate first (`packed_gated_product`); an up-first projection is read apart, as
        # its reference splits it.
        if not self._packed() or self.packed_order[0] != 'gate_proj':
            return None
        return self.gate_up_proj(x).reshape(*x.shape[:-1], 2, self.hidden_features)

    def _gate_and_up(self, x):
        """The gate and up projections of `x`, each its own output: side by side where a launch takes them
        (`side_by_side`, `gate_up`'s selector: one launch over both kernels' columns, each read where it
        lies, their input gradient chained in one accumulator), else each its own call."""
        plan = side_by_side((self.gate_proj, self.up_proj), x, Choice.GATE_UP)
        return plan() if plan is not None else (self.gate_proj(x), self.up_proj(x))

    def _activation(self) -> GatedActivation | Activation:
        """The gated product's activation (a name `gated_product` reads, or Situ), else the
        ungated MLP's function."""
        if self.activation == XIELU:
            return self._learned
        if isinstance(self.activation, str) and self.activation in UNGATED:
            # A named activation is one region wherever it runs (`ungated_activation`).
            return functools.partial(ungated_activation, self.activation)
        return self.activation

    def _learned(self, hidden):
        """The ungated MLP's learned activation (`Xielu`)."""
        return self.act_fn(hidden)

    def _gated(self) -> bool:
        return isinstance(self._activation(), (str, Situ))

    def _packed(self) -> bool:
        """Whether one `gate_up_proj` holds the gate and up projections: the
        layer's own layout, or a server's packing of the two."""
        return self.packed or holds_group(self, 'gate_up_proj')

    def _group(self) -> ProjectionGroup:
        """A gated MLP's gate and up projections, packed as `gate_up_proj`."""
        if sorted(self.packed_order) != ['gate_proj', 'up_proj']:
            raise ValueError(f"packed_order orders gate_proj and up_proj, not {self.packed_order}")
        return ProjectionGroup.of(tuple(self.path), 'gate_up_proj', self.packed_order, self.projections())

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        """Its group (`_group`) where it is gated and its variables hold it
        (`ProjectionSites`), which `setup` reads packed in the members' place."""
        if not self._gated():
            return ()
        group = self._group()
        return (group,) if group.held(self.variables.get('params', {})) else ()


def geglu_feed_forward(dim: int, *, approximate: bool = True, **fields) -> GatedMLP:
    """diffusers' `FeedForward`: a GEGLU to four times `dim` and back, biased, its gate and up
    projections packed as the checkpoint keeps them, the up projection first; `approximate` is the
    gate's tanh form of GELU, else the erf form, and `fields` any other `GatedMLP` field."""
    return GatedMLP(hidden_features=4 * dim, out_features=dim,
                    activation='geglu' if approximate else 'geglu_exact', use_bias=True, packed=True,
                    packed_order=('up_proj', 'gate_proj'), **fields)


__all__ = ["GatedMLP", "geglu_feed_forward"]
