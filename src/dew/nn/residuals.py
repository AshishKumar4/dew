"""The names a block gives the values it runs (`jax.ad_checkpoint.checkpoint_name`), which a remat
policy saves, offloads or recomputes by (`dew.nn.backbones.decoder_block.RematPolicy`): each declared
once, here, and named by its member where it is marked."""

import contextlib
import enum

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.interpreters import ad, batching, mlir

from dew import _cache
from dew.nn import programs


class Residual(enum.StrEnum):
    """A value a block names as it runs (`checkpoint_name`), each after the op that produced it:
    `normed` a pre-norm's output as its sublayer's projections read it, the rows each of their weights'
    gradients reads, which a rung keeping it spares the norm's replay in the backward (a seam norm's too,
    `dew.nn.norms.RMSNorm.seam`), `mixer_normed` a mixer's own norm's output as its out projection reads it
    (a gated delta net's gated norm, whether its chunked op's epilogue forms it or XLA does), which a rung
    keeping it spares that norm's replay, `kv_proj` latent attention's fused `kv_b_proj`, `output_gate` a
    gated attention's gate (`gate_proj`) before it scales the context, `attention_output` the
    attention call's result (`scaled_dot_product_attention`'s, local
    attention's), which a remat policy saves rather than replay the kernel
    (`dew.nn.dit`), `attention_kept` what the attention rule's backward reads of its forward (its
    residuals' tuple, `attention_rime.attend`'s), which a rung keeping it spares the
    forward's replay in the backward, `context`
    a mixer's output before `o_proj`, the attention kernel's or a recurrence's,
    `scan` a recurrence's (an SSM's or a delta rule's) alone, which a backward
    that drops it recomputes by running the scan again, `conv` a
    linear-attention or SSM mixer's short conv output (`causal_conv1d`,
    its queries, keys and values for a delta rule), `delta_decay`,
    `delta_inverse` and `delta_memory` the rule's cumulated decay, chunk inverse
    and memory (with `w` and the corrected values) the port saves for its
    backward (`dew.nn.kernels.fla_gdn`), `delta_in_proj` a gated delta net's input projections' outputs
    (the conv's input, its output gate's and its gates'), `delta_out_proj` its output projection's, and
    `delta_proj` the legacy aggregate name covering both (`dew.nn.linear.GatedDeltaNet`), `memory_carry` an
    in-context memory's
    network and momentum as each chunk of its scan hands them on
    (`dew.nn.memory.CARRY`), `memory_chunk` the values a chunk of its scan
    computes for its backward (each token's inner gradients and steps), which a
    rung recomputing it has the chunk recompute from its carry. `gated_product` is the rounded activation
    between gate/up and down; only a rung naming it retains it. `mx_codes` an MX projection's rows coded
    transposed and its matrix coded along its width, which its forward codes in one read with the ones it
    reads itself and a rung naming them keeps for the backward's products, none coded again there
    (`dew.nn.kernels.projections`' held codes), each a byte a value beside what the rung keeps.
    `log_linear_levels` is log-linear attention's reads of its levels above a block, each level's held
    memory, its readers and their read (`dew.nn.kernels.log_linear._levels_above`), a right half's whole
    of every chunk a level, which a rung that saves names and not it recomputes with its block, and a rung
    recomputing it (`RECOMPUTED`) a level at a time. A remat policy picks from these; a name off the list is
    a typo that would otherwise recompute silently."""

    NORMED = 'normed'
    MIXER_NORMED = 'mixer_normed'
    Q_PROJ = 'q_proj'
    K_PROJ = 'k_proj'
    V_PROJ = 'v_proj'
    KV_PROJ = 'kv_proj'
    O_PROJ = 'o_proj'
    OUTPUT_GATE = 'output_gate'
    ATTENTION_OUTPUT = 'attention_output'
    ATTENTION_KEPT = 'attention_kept'
    CONTEXT = 'context'
    SCAN = 'scan'
    CONV = 'conv'
    DELTA_DECAY = 'delta_decay'
    DELTA_INVERSE = 'delta_inverse'
    DELTA_MEMORY = 'delta_memory'
    DELTA_PROJ = 'delta_proj'
    DELTA_IN_PROJ = 'delta_in_proj'
    DELTA_OUT_PROJ = 'delta_out_proj'
    MEMORY_CARRY = 'memory_carry'
    MEMORY_CHUNK = 'memory_chunk'
    GATE_PROJ = 'gate_proj'
    UP_PROJ = 'up_proj'
    GATED_PRODUCT = 'gated_product'
    MX_CODES = 'mx_codes'
    DOWN_PROJ = 'down_proj'
    LOG_LINEAR_LEVELS = 'log_linear_levels'


QKV_RESIDUALS = (Residual.Q_PROJ, Residual.K_PROJ, Residual.V_PROJ, Residual.KV_PROJ)
"""An attention's input projections' names."""
ATTENTION_RESIDUALS = (*QKV_RESIDUALS, Residual.O_PROJ)
"""An attention's projections' names."""
MLP_RESIDUALS = (Residual.GATE_PROJ, Residual.UP_PROJ, Residual.DOWN_PROJ)
"""A feed-forward's names, the dense MLP's and the routed experts' alike."""
DELTA_RESIDUALS = (Residual.DELTA_DECAY, Residual.DELTA_INVERSE, Residual.DELTA_MEMORY)
"""A delta rule's saved names (`dew.nn.kernels.fla_gdn`)."""
MEMORY_RESIDUALS = (Residual.MEMORY_CARRY, Residual.MEMORY_CHUNK)
"""An in-context memory's carry (`dew.nn.memory.CARRY`) and its chunks' own values (`dew.nn.memory.CHUNK`)."""
RESIDUALS = tuple(Residual)
"""Every name a block marks (`Residual`): a remat policy picks from these, a name off them a typo that would
otherwise recompute silently."""
GATHERED_WEIGHTS = 'gathered_weights'
"""A layer's compute weight gathered whole from its shards where a product reads it (`sharding.on_shards`'
`gathered` operands, `dew.nn.moe`'s expert banks), named on the gathered value itself. No `Residual`, so no
remat policy names it: a step saves it only where its plan keeps gathered weights (`keeping_gathered`), the
forward's copy read by the backward's recompute and products at the cost of holding every layer's across the
step; otherwise the recompute gathers it again."""

SELECTION = 'selection'
"""A sparse attention's selection as its kernel reads it (QSA's keys' bits, `dew.nn.qsa.qsa_bits`), named on
it: integers no derivative reads, a bit a query and key at most, whose replay in a backward runs the whole
indexer again (its projection, scores and top-k). No `Residual`, so no rung picks it: every remat saves it
(`with_gathered`)."""


@contextlib.contextmanager
def keeping_gathered(kept: bool = True):
    """Trace the step inside with each layer's gathered weights kept for its backward or not
    (`dew._cache.GATHERED`, which JAX keys its traces on): every block's remat saves them beside its rung's
    names (`with_gathered`), a launch's product per shard gathering its weight in its map
    (`dew.nn.kernels.projections.mapped_shards`) and the partitioner's reading its weight gathered whole
    before it (`dew.nn.kernels.projections.held_whole`), each gathered value named (`GATHERED_WEIGHTS`)."""
    with _cache.GATHERED(new_value=kept):
        yield


def keeps_gathered() -> bool:
    """Whether the step traced keeps each layer's gathered weights for its backward (`keeping_gathered`)."""
    return bool(_cache.GATHERED.value)


def with_gathered(names) -> tuple[str, ...]:
    """`names` a remat saves, with every layer's selection (`SELECTION`) and the gathered weights' where the
    step traced keeps them (`keeps_gathered`)."""
    return (*names, SELECTION, GATHERED_WEIGHTS) if keeps_gathered() else (*names, SELECTION)


ATTENTION_CONTEXT_RESIDUALS = (*ATTENTION_RESIDUALS, Residual.CONTEXT, Residual.ATTENTION_KEPT)
"""An attention mixer's names: its projections, its context and what its attention's kernel route kept for
its backward (`Residual.ATTENTION_KEPT`), which a rung keeping the context keeps beside it."""
DELTA_RULE_RESIDUALS = (Residual.CONTEXT, Residual.SCAN, Residual.CONV, *DELTA_RESIDUALS)
"""A delta-rule mixer's names: its scan's output as its context and as a scan, its convolution's output,
the delta rule's three."""


RECOMPUTED = _cache.RECOMPUTED
"""The residuals a decoder block's remat rung has the layers that compute them recompute, the block
keeping every other (`dew.nn.backbones.decoder_block.RematPolicy.recompute`), its `value` None outside a
rung: a delta rule traced inside recomputes its memory in its backward where this names 'delta_memory'
(`dew.nn.kernels.recurrence_chunk._blocked_rule`), and keeps it otherwise, and log-linear attention its
level reads a level at a time where it names 'log_linear_levels' (`recomputed_levels`). A block sets it as
it traces its layers (`recomputing`); a context JAX keys its traces on (`dew._cache`), held here beside the
names, so a block reads it without importing a recurrence's kernels."""

RETAINED = _cache.RETAINED
"""Names a checkpoint rung explicitly saves or offloads, including values a fused route may not write."""

def retains(name: str) -> bool:
    """Whether the rung traced here keeps `name` (`RETAINED`), asked by a producer that makes the value it
    names wherever its rung keeps it (a gated feed-forward's product), of the rung alone and of nothing it
    traces; one it does not keep it offers (`offer`)."""
    return name in RETAINED.value


offered_p = programs.register_positionwise(jcore.Primitive("dew_offered_residual"))
"""A value marked with the residual its producer would keep beside it where its rung kept the name
(`offer`): the value itself, every lowering's, derivative's and batch's (its tangent unmarked, so a
backward prices nothing), its parameters the residual's `name` and its bytes a byte of the value (`scale`),
which a batch of the value scales with it."""
offered_p.def_impl(lambda value, **_: value)
offered_p.def_abstract_eval(lambda value, **_: value)
mlir.register_lowering(offered_p, lambda ctx, value, **_: [value])
ad.primitive_jvps[offered_p] = lambda primals, tangents, **params: (offered_p.bind(*primals, **params),
                                                                    tangents[0])
batching.defvectorized(offered_p)


def offer(name: str, value: jax.Array, held: int | None = None) -> jax.Array:
    """`value` marked with the residual `name` its producer would keep where its rung kept it, keeping it
    nowhere here (`retains`): `held` bytes of it beside `value` (`value`'s own where None). The step's own
    trace then holds what keeping it would, which a planner prices as it prices a name a rung saves
    (`dew.training.keeping.priced_saves`), lowering no other step to (row 19356). The value is `value`
    itself."""
    size = value.size * jnp.dtype(value.dtype).itemsize
    return offered_p.bind(value, name=str(name), scale=1.0 if held is None else held / size)


OFFLOADED = _cache.OFFLOADED
"""Names a checkpoint rung explicitly offloads to pinned host memory."""


def _together_in(left: Residual, right: Residual, retained, offloaded) -> bool:
    """Both names retained in the same memory (`retained`, `offloaded`), on device or on host."""
    return left in retained and right in retained and (left in offloaded) == (right in offloaded)


def _same_destination(left: Residual, right: Residual, retained, offloaded) -> bool:
    """Both names placed alike by `(retained, offloaded)`: both in the same memory or neither retained."""
    return (left in retained) == (right in retained) and (
        left not in retained or _together_in(left, right, retained, offloaded))


def _retained_together(left: Residual, right: Residual) -> bool:
    """Both names retained in the same memory, on device or on host."""
    return _together_in(left, right, RETAINED.value, OFFLOADED.value)


def _one_destination(left: Residual, right: Residual) -> bool:
    """Both names kept alike by the rung a block traces under (`recomputing`'s scope, `RECOMPUTED` set): both
    retained in the same memory, on device or on host, or neither retained (a block of no remat saving
    whatever its backward reads, or recomputing both). Outside any such scope a caller's own policy keeps
    what it names (`jax.checkpoint`'s `save_only_these_names`), its destinations unknown: none shared."""
    if RECOMPUTED.value is None:
        return False
    return _same_destination(left, right, RETAINED.value, OFFLOADED.value)


def forward_policy_decisions(retained: frozenset[str],
                             offloaded: frozenset[str]) -> tuple[bool, bool, bool, bool, bool]:
    """Forward-affecting residual placement decisions for a block policy's `(retained, offloaded)` sets:
    whether any residual is retained, whether gated product or MX codes are retained, whether gate and up
    projections share one destination (`gate_up_apart`), and whether attention context coalesces
    (`coalesced_context`)."""
    return (
        bool(retained),
        Residual.GATED_PRODUCT in retained,
        Residual.MX_CODES in retained,
        _same_destination(Residual.GATE_PROJ, Residual.UP_PROJ, retained, offloaded),
        _together_in(Residual.ATTENTION_KEPT, Residual.CONTEXT, retained, offloaded),
    )


def gate_up_apart() -> bool:
    """Whether the rung a block traces under places a feed-forward's gate and up projections apart (one
    retained where the other is not, or one on the device where the other is offloaded: `_one_destination`),
    so a value holding both (a packed projection's) splits, each half named alone and placed as the rung
    places it; one value keeps both names where the rung places them alike, or traces under none. Named once
    under both, the value lay where its outer name's placement said, the other's ignored (a gate offloaded
    beside its up saved stayed whole on the device)."""
    return RECOMPUTED.value is not None and not _one_destination(Residual.GATE_PROJ, Residual.UP_PROJ)


def coalesced_context() -> bool:
    """Whether ungated attention can reuse its retained context."""
    return _retained_together(Residual.ATTENTION_KEPT, Residual.CONTEXT)


def chain_names(*, grouped: bool = False) -> tuple[str, ...]:
    """The names a gated MLP's recipe chain keeps its products under (`projections.recipe_chain`'s `names`):
    its gate's and up's, and its hidden activation's where the rung retains the gated product, which the
    chain then keeps as a residual its backward reads (an MXFP8 chain's gated launch forms it).
    A grouped chain keeps one packed value where both names share a destination (`_one_destination`): a
    policy separating the gate's and the up's alone splits it."""
    kept = (Residual.GATED_PRODUCT,) if retains(Residual.GATED_PRODUCT) else ()
    gate, up = Residual.GATE_PROJ, Residual.UP_PROJ
    return (gate, gate if grouped and _one_destination(gate, up) else up, *kept)


def recurrence_output(x):
    """A recurrence's output `x` under both names a remat policy reads it by: `Residual.SCAN`, the
    recurrence's own, and `Residual.CONTEXT`, a mixer's output before its out projection, as MaxText's recipes
    keep it. A mixer whose gated norm follows its recurrence names the output the norm reads so, never the
    normed output (`dew.nn.kernels.recurrence_chunk`): a rung keeping it keeps one array a layer and forms the
    norm again in XLA for the out projection's pullback (row 14433), which the rung keeping the normed output
    beside it (`Residual.MIXER_NORMED`) does not."""
    return checkpoint_name(checkpoint_name(x, Residual.SCAN), Residual.CONTEXT)


def recomputed_memory() -> bool:
    """Whether the layers traced here recompute the delta rule's memory in their backward (`RECOMPUTED`): the
    port's rule and the portable math's walk keep it or form it again by it (`recurrence_chunk._blocked_rule`,
    `_walk_once`)."""
    return Residual.DELTA_MEMORY in (RECOMPUTED.value or ())


def recomputed_levels() -> bool:
    """Whether the layers traced here recompute log-linear attention's level reads in their backward
    (`RECOMPUTED` naming 'log_linear_levels'): each level's read a region of its own
    (`dew.nn.kernels.log_linear._levels_above`), which bounds one call's backward at a level's reads where
    kept it held every level's."""
    return Residual.LOG_LINEAR_LEVELS in (RECOMPUTED.value or ())


@contextlib.contextmanager
def recomputing(names: tuple[str, ...] | None, *, retained: tuple[str, ...] = (),
                offloaded: tuple[str, ...] = ()):
    """Install a rung's recomputed, retained and offloaded names; None restores a trace with no rung."""
    with (RECOMPUTED(new_value=None if names is None else tuple(names)),
          RETAINED(new_value=tuple(retained)),
          OFFLOADED(new_value=tuple(offloaded))):
        yield


def memory_chunks(laid, *operands):
    """An in-context memory's chunks in turn (`lax.scan`) from its call's own `operands`: `laid(*operands)`
    gives `(body, carry, xs)`, its pure layout of them into chunks (pads, transposes, casts, its entering
    carry) and `body(carry, x) -> (carry, outputs)`, run over `xs` with the memory's remat seams
    (`MEMORY_RESIDUALS`): each chunk's entering carry named its carry (`Residual.MEMORY_CARRY`), the carry it
    leaves with its outputs its chunk's own values (`Residual.MEMORY_CHUNK`). Where the run's rung recomputes
    the chunks (`RECOMPUTED`, read at the call) the layout and the scan are one recompute region over the
    operands, saving each chunk's entering carry and what the rung itself keeps (`RETAINED`), so the backward
    lays the chunks out again from the operands and recomputes each from the carry it entered with: laid out
    before the region, the scan kept its chunk-laid copies of a call's queries, keys and values, three fp32
    copies a call's size (row 14639). One driver for every memory's chunks (`dew.nn.memory`'s, the
    mini-batched forms', `dew.nn.kernels.recurrence_inner`)."""
    import jax
    from jax.ad_checkpoint import checkpoint_name

    recomputed = Residual.MEMORY_CHUNK in (RECOMPUTED.value or ())

    def walked(*operands):
        body, carry, xs = laid(*operands)

        def chunk(entered, x):
            return checkpoint_name(body(entered, x), Residual.MEMORY_CHUNK)

        # Each chunk recomputed from the carry it entered with where the rung recomputes them, that carry
        # named outside the chunk's own recompute, so the region's policy keeps it.
        step = jax.checkpoint(chunk, prevent_cse=False) if recomputed else chunk

        def named(carry, x):
            return step(checkpoint_name(carry, Residual.MEMORY_CARRY), x)

        return jax.lax.scan(named, carry, xs)

    if not recomputed:
        return walked(*operands)
    policy = jax.checkpoint_policies.save_only_these_names(Residual.MEMORY_CARRY, *RETAINED.value)
    return jax.checkpoint(walked, policy=policy)(*operands)
