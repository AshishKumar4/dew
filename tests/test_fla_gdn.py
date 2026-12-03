"""The fla port's kernels (dew.nn.kernels.fla_gdn) against their math in XLA.

Host tests interpret the kernels: they hold the block specs, the grids and each kernel's formulation
to the XLA expression of the same fla kernel with the same dtypes. Triton's own arithmetic and the
speed against fla's kernels are the GPU session's (c53 onwards).
"""


import fla_gdn_support as support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from delta_rule_support import fla_side, recurrence, through
from flax import linen as nn
from generation_support import interprets
from port_support import row_names_port
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, widened, with_gradients
from sharded import assert_runs_per_shard

from dew.nn.kernels import fla_gdn, generation, recurrence_algebra, recurrence_chunk
from dew.nn.kernels.lowered import triton_calls
from dew.nn.kernels.recurrence_chunk import fla_rule
from dew.nn.linear import GatedDeltaNet
from dew.nn.precision import l2norm

pytestmark = pytest.mark.kernel

INTERPRETED = interprets()

SHARDED_SEEDS = {False: 64, True: 8}
"""The per-shard contract's declared draws (check 1, `sharded.assert_runs_per_shard`) with a decay per
head and per key dimension, sized by `seeds_for`: the fewest for which one device compared with itself
resolves the factor."""


def cumulated_decay(key, batch, length, value_heads, width=None):
    """A base-2 decay cumulated within each 64-token chunk, per head `[B, T, HV]` or per key dimension
    `[B, T, HV, K]` (fla's gk), as the kernels take it: fp32 (`cumulated`), from a
    float64 sum."""
    shape = (batch, length, value_heads) + (() if width is None else (width,))
    step = np.asarray(-jnp.exp(jax.random.normal(key, shape) - 3.0) * fla_gdn.RCP_LN2, np.float64)
    return jnp.asarray(np.cumsum(step.reshape(batch, length // 64, 64, *shape[2:]), axis=2).reshape(shape),
                       jnp.float32)


def drawn_keys(stream: int, seed: int, count: int):
    """`count` keys of `seed`'s own stream among a site's (`stream`), keyed by the whole seed, as check 1's
    sizing needs (`seeds_for`)."""
    return jax.random.split(jax.random.fold_in(jax.random.key(stream), seed), count)


def assert_kernel_on_par(kernel, reference, draw, label: str) -> None:
    """A kernel against its expression in XLA with the same roundings (`fla_gdn_support`'s reference): the
    same shapes and dtypes, and every output on par with the reference's from float64 over the site's
    declared draws (check 1, `KERNEL_SEEDS`), the reference's expression on the inputs widened its truth
    (`support.computed_at`). Interpreted alone, where the kernel's arithmetic is the reference's: natively
    the port takes fla's own, an fp32 call's products one TF32, about 2000 times an exact product's error
    (row 10860, M-JS-164-gh200), and every call's exponentials Triton's approximate `exp2`, which put a bf16
    `chunk_bwd_dqkwg` 1.7 times the expression's distance (row 10947); the GPU tier holds the port to fla's
    own outputs in each dtype instead (`the_port_is_as_exact_as_fla`, `FLA_DTYPES`, bf16 among them:
    M-JS-180-a100)."""
    if not INTERPRETED:
        pytest.skip("a kernel's XLA expression holds the interpreted port's arithmetic alone")

    def laid(arm):
        return jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), jax.eval_shape(arm, *draw(0)))

    assert laid(kernel) == laid(reference)
    assert_as_exact(kernel, reference, draw, label, seeds=KERNEL_SEEDS.get(label, FEWEST_SEEDS))


def site_label(kernel: str, shape, dtype, *details: str) -> str:
    """A kernel site's label: the kernel, its shape and dtype, and what else its parameters pick."""
    return " ".join((kernel, "x".join(map(str, shape)), jnp.dtype(dtype).name, *details))


KERNEL_SEEDS = {"prepare_wy_repr_bwd 1x128x2x2x64x64 float32": 16}
"""The kernel sites' declared seeds for check 1 (`assert_kernel_on_par`) past the fewest, by label: every
kernel site sized by `seeds_for` on armada's CPUs (2026-11-14, fla-size at 1cc5e78a05e), each the fewest
(`FEWEST_SEEDS`) but these."""


def separated_prefix(g):
    """A cumulated decay as the kernels take it, its whole part and fraction (`algebra.separated`), exact."""
    return recurrence_algebra.separated(g, jnp.zeros_like(g))


def no_terms(g, chunk=64):
    """The WY backward's query-side decay terms where there are none, as fla calls it: zero pairs and
    tokens."""
    return jnp.zeros((*g.shape, chunk), jnp.float32), jnp.zeros(g.shape, jnp.float32)


def output_operands(batch, length, key_heads, value_heads, width, columns, dtype, chunk=64, seed=0):
    keys = drawn_keys(0, seed, 5)
    q = l2norm(jax.random.normal(keys[0], (batch, length, key_heads, width))).astype(dtype)
    k = l2norm(jax.random.normal(keys[1], (batch, length, key_heads, width))).astype(dtype)
    v = jax.random.normal(keys[2], (batch, length, value_heads, columns)).astype(dtype)
    memory = (batch, length // chunk, value_heads, width, columns)
    h = (0.1 * jax.random.normal(keys[3], memory)).astype(dtype)
    return q, k, v, h, cumulated_decay(keys[4], batch, length, value_heads)


def wy_math(k, v, beta, g, chunk=64):
    """`(w, u, inverse)` from `(k, v, beta, g)` per chunk and head (`support.wy`): the WY representation in
    whatever dtype it is given."""
    return support.wy(*(support.head_chunks(x, chunk) for x in (k, v, beta, g)))


def wy_operands(stream: int, seed: int, batch, length, key_heads, value_heads, width, columns, dtype):
    """A WY backward's operands, `(k, v, beta, g, a, dw, du)`: `a` the inverse its matrix has, rounded to
    `dtype` as the forward stores it."""
    keys = drawn_keys(stream, seed, 6)
    k = l2norm(jax.random.normal(keys[0], (batch, length, key_heads, width))).astype(dtype)
    v = jax.random.normal(keys[1], (batch, length, value_heads, columns)).astype(dtype)
    beta = jax.nn.sigmoid(jax.random.normal(keys[2], (batch, length, value_heads))).astype(dtype)
    g = cumulated_decay(keys[3], batch, length, value_heads)
    dw = jax.random.normal(keys[4], (batch, length, value_heads, width)).astype(dtype)
    du = jax.random.normal(keys[5], (batch, length, value_heads, columns)).astype(dtype)
    with jax.enable_x64(new_val=True):
        group = value_heads // key_heads
        operands = widened((jnp.repeat(k, group, axis=2), v, beta, np.asarray(g, np.float64)))
        inverse = np.asarray(wy_math(*operands)[2])
    a = jnp.asarray(np.moveaxis(inverse, 2, 3).reshape(batch, length, value_heads, 64), dtype)
    return k, v, beta, g, a, dw, du


def wy_backward(k, v, beta, g, a, dw, du, dk=None):
    """The port's WY backward (`fla_gdn.prepare_wy_repr_bwd`) as fla calls it, with no query-side decay
    terms."""
    whole, fraction = separated_prefix(g)
    return fla_gdn.prepare_wy_repr_bwd(k, v, beta, whole, a, dw, du, dk, terms=no_terms(g), g_lo=fraction,
                                       interpret=INTERPRETED)


def through_operands(rule):
    """`rule` as an arm of a rule site: its output, final memory and six gradients (`through`) of the eight
    operands `support.delta_operands` draws."""
    def run(q, k, v, g, beta, h0, do, dht):
        return through(rule, do, dht)(q, k, v, g, beta, h0)
    return run


def rule_seeds(label: str) -> int:
    """A rule site's declared seeds for check 1 (`RULE_SEEDS`)."""
    return RULE_SEEDS.get(label, FEWEST_SEEDS)


RULE_SEEDS = {"the ported rule float32": 32,
              "fla_rule at heads, widths and length (1, 2, 64, 64, 100)": 32,
              "fla_rule at heads, widths and length (1, 3, 64, 64, 64)": 32,
              "fla_rule at heads, widths and length (2, 6, 32, 96, 70)": 16,
              "fla_rule at heads, widths and length (1, 2, 96, 160, 64)": 64,
              "a gated delta net on fla against it on xla, float32": 128,
              "a gated delta net on fla against it on xla, bfloat16": 64}
"""The rule sites' declared seeds for check 1 past the fewest, by label: every rule site sized by `seeds_for`
on armada's CPUs (2026-11-14, fla-size at 4dd1acd05ea and 1cc5e78a05e), each the fewest (`FEWEST_SEEDS`) but
these."""


@pytest.mark.mesh(devices=2)
def test_inside_a_shard_map_that_checks_varying_axes_the_rule_runs():
    """A Pallas call cannot run where a caller's `shard_map` checks varying axes over operands that
    vary (its results state no varying type): under an A100's row, which names the port, the rule
    still runs inside such a map, its outputs and gradients finite."""
    from jax.sharding import Mesh, PartitionSpec

    keys = jax.random.split(jax.random.key(83), 6)
    q = l2norm(jax.random.normal(keys[0], (2, 64, 1, 64)))
    k = l2norm(jax.random.normal(keys[1], (2, 64, 1, 64)))
    v = jax.random.normal(keys[2], (2, 64, 2, 64))
    g = -jnp.exp(jax.random.normal(keys[3], (2, 64, 2)) - 2.0)
    beta = jax.nn.sigmoid(jax.random.normal(keys[4], (2, 64, 2)))
    do = jax.random.normal(keys[5], v.shape)
    rows = PartitionSpec("data")
    mapped = jax.shard_map(lambda *operands: recurrence_chunk.chunk_gated_delta_rule(*operands)[0],
                           mesh=Mesh(np.asarray(jax.devices()[:2]), ("data",)), in_specs=(rows,) * 5,
                           out_specs=rows, check_vma=True)

    def run():
        return jax.jit(jax.value_and_grad(lambda *operands: jnp.sum(mapped(*operands) * do),
                                          argnums=range(5)))(q, k, v, g, beta)

    with generation.assumed("sm80"):
        got = run()
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(got))


@pytest.mark.parametrize("dtype", [
    # The fp32 site's 128 seeds took 137 to 148 s in one process (row 12443): four map tasks of 32.
    pytest.param(jnp.float32, id="float32", marks=pytest.mark.check1_shards(seeds=128, per_task=32)),
    pytest.param(jnp.bfloat16, id="bfloat16")])
def test_a_gated_delta_net_on_fla_matches_it_on_xla(dtype):
    """The layer where a GPU runs the port hands it its projections' dtype and its keys on their own
    heads: its output and its parameters' and input's gradients on par with the same layer on the portable
    rule (check 1), each held to the layer in float64, the portable rule's, as the truth."""
    layer = GatedDeltaNet(emb_features=64, num_k_heads=1, num_v_heads=2, head_k_dim=64, head_v_dim=64,
                          dtype=dtype)
    wide = layer.clone(dtype=jnp.float64)

    def draw(seed):
        keys = drawn_keys(23, seed, 3)
        x = jax.random.normal(keys[0], (2, 72, 64)).astype(dtype)
        with row_names_port("gated_delta_rule", "fla", port=False):
            params = nn.unbox(layer.init(keys[1], x))
        return params, x, jax.random.normal(keys[2], x.shape).astype(dtype)

    def on(module, *, port: bool):
        def applied(params, x):
            with row_names_port("gated_delta_rule", "fla", port=port):
                return module.apply(params, x)
        return with_gradients(applied)

    def laid(*, port: bool):
        shapes = jax.eval_shape(on(layer, port=port), *draw(0))
        return jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), shapes)

    assert laid(port=True)[0][1] == dtype
    assert laid(port=True) == laid(port=False)
    label = f"a gated delta net on fla against it on xla, {jnp.dtype(dtype).name}"
    assert_as_exact(on(layer, port=True), on(layer, port=False), draw, label, seeds=rule_seeds(label),
                    truth_fn=on(wide, port=False))


@pytest.mark.parametrize("width", [192, 256])
def test_dews_fla_rule_takes_wide_keys_up_to_fla_s_256_in_bf16(width):
    """192- and 256-wide bf16 keys on the port, the 192 padded to 256, a width every key block of
    the configs divides: the output and final memory on par with fla's chunked rule in XLA with fla's
    roundings (`support.reference_rule`) by check 1, truth the token recurrence in float64. A coverage check
    of the shapes; the port trained natively is held to float64 on a GPU by tests/test_gpu_recurrence.py's
    port cells."""
    def draw(seed):
        keys = drawn_keys(59, seed, 5)
        q = l2norm(jax.random.normal(keys[0], (1, 64, 1, width))).astype(jnp.bfloat16)
        k = l2norm(jax.random.normal(keys[1], q.shape)).astype(jnp.bfloat16)
        v = jax.random.normal(keys[2], (1, 64, 2, 64)).astype(jnp.bfloat16)
        g = -jnp.exp(jax.random.normal(keys[3], v.shape[:3]) - 3.0)
        beta = jax.nn.sigmoid(jax.random.normal(keys[4], v.shape[:3])).astype(jnp.bfloat16)
        return q, k, v, g, beta

    def from_zero(rule):
        def run(q, k, v, g, beta):
            return rule(q, k, v, g, beta, jnp.zeros((1, 2, width, 64), jnp.result_type(v, jnp.float32)))
        return run

    label = f"fla_rule with bf16 keys {width} wide"
    def theirs(*args):
        return support.reference_rule(*args, width ** -0.5)

    assert_as_exact(fla_rule, from_zero(theirs), draw, label, seeds=rule_seeds(label),
                    truth_fn=from_zero(recurrence))


ROUTES = {
    # label: the queries', keys' and values' dtypes, the key width, the values' heads and width, the
    # mode, whether the GPU's row names the port, and whether the rule takes the port there.
    "mixed dtypes": ((jnp.bfloat16, jnp.float32, jnp.bfloat16), 64, (2, 64), "reverse", True, True),
    "bf16 keys 256 wide": ((jnp.bfloat16,) * 3, 256, (2, 64), "reverse", True, True),
    "forward mode": ((jnp.bfloat16,) * 3, 64, (2, 64), "forward", True, True),
    "fp32 keys 256 wide": ((jnp.float32,) * 3, 256, (2, 64), "reverse", True, False),
    "bf16 keys 512 wide": ((jnp.bfloat16,) * 3, 512, (2, 64), "reverse", True, False),
    "a row naming XLA": ((jnp.bfloat16,) * 3, 64, (2, 64), "reverse", False, False),
}


def routed_operands(dtypes, width, heads, seed=0):
    """A rule's operands over 128 tokens, one key head serving `heads[0]` value heads `heads[1]` wide,
    each in its dtype, the decay and memory in fp32, beta in the values' dtype."""
    keys = jax.random.split(jax.random.key(seed), 6)
    value_heads, columns = heads
    q, k = (l2norm(jax.random.normal(key, (1, 128, 1, width))).astype(dtype)
            for key, dtype in zip(keys[:2], dtypes[:2], strict=True))
    v = jax.random.normal(keys[2], (1, 128, value_heads, columns)).astype(dtypes[2])
    g = -jnp.exp(jax.random.normal(keys[3], (1, 128, value_heads)) - 3.0)
    beta = jax.nn.sigmoid(jax.random.normal(keys[4], (1, 128, value_heads))).astype(dtypes[2])
    h0 = 0.1 * jax.random.normal(keys[5], (1, value_heads, width, columns))
    return q, k, v, g, beta, h0


def run_rule(rule, mode, operands, cotangents):
    """`rule` on `operands` as a layer runs it: its output, final memory and operands' gradients under
    `cotangents`, or under `jax.jvp` inside `forward_mode_attention` its output, final memory and
    their tangents along `cotangents`."""
    from dew.nn.attention import forward_mode_attention

    if mode == "reverse":
        return through(rule, *cotangents)(*operands)
    with forward_mode_attention():
        return jax.jvp(rule, operands, cotangents)


def route_cotangents(mode, operands):
    """The output's and final memory's cotangents, or each operand's tangent under `jax.jvp`."""
    if mode == "reverse":
        drawn = jax.random.split(jax.random.key(7), 2)
        return tuple(jax.random.normal(key, operands[index].shape)
                     for key, index in zip(drawn, (2, 5), strict=True))
    return tuple(jax.random.normal(jax.random.fold_in(jax.random.key(7), index), x.shape, x.dtype)
                 for index, x in enumerate(operands))


REMAT_ROWS, REMAT_LENGTH = 4, 256
"""Each remat draw's rows and tokens: at one row of 64 with the parameters held fixed, the reference
compared with itself did not resolve within 512 seeds on an A100 (`in_proj_b`'s and the norm's
gradients, a few sums over one draw's few tokens); with fresh parameters a draw, one row of 64 took
512 seeds, two of 128 took 256, and four of 256 take 64, as eight of 512 do."""

REMAT_SEEDS = 64
"""Each remat policy's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` on an
A100 (2026-10-21), where the policies' programs differ: the fewest for which the layer's gradient
without remat compared with itself resolves the factor in every leaf, truth the float64 layer's
gradient. The three policies share that reference, the draw and the truth, so one sizing gives all
three."""


@pytest.mark.parametrize("policy", [None, {"recompute": ("delta_memory",)},
                                    {"save": ("context", "delta_decay", "delta_inverse")}])
def test_a_remat_policy_changes_no_gradient(policy):
    """A block's remat policy over the port's named residuals (`residuals.RESIDUALS`): none,
    'all_but_delta_memory', which the block applies by tracing its layers recomputing that name
    (`residuals.recomputing`) rather than by a checkpoint policy, and a policy saving the output,
    decay and inverse. Each computes the gradients the layer computes without remat, on
    par with it by check 1 (`assert_as_exact`) over fresh parameters and inputs drawn from each seed
    (`REMAT_ROWS` rows of `REMAT_LENGTH` tokens), truth the float64 layer's gradient. A GPU compiles
    the remat step as another program, whose roundings differ: on an H100 even the XLA math's A_log
    gradient moved by 5.4e-5 relative between the two, the remat one nearer float64. The port is named
    inside the loss each arm runs (`row_names_port`), under check 1's own scope, which would hand an fp32
    call on to XLA."""
    from dew.nn.backbones.decoder_block import remat_policy
    from dew.nn.residuals import recomputing

    layer = GatedDeltaNet(emb_features=64, num_k_heads=1, num_v_heads=2, head_k_dim=64, head_v_dim=64)
    initialize = jax.jit(lambda *args: nn.unbox(layer.init(*args)))

    def loss(params, x):
        with row_names_port("gated_delta_rule", "fla"):
            return jnp.sum(layer.apply(params, x) ** 2)

    rung = None if policy is None else remat_policy(policy)
    if rung is None:
        remat = loss
    elif rung.recompute:
        def remat(params, x):
            with recomputing(rung.recompute):
                return loss(params, x)
    else:
        remat = jax.checkpoint(loss, policy=rung.checkpoint_policy())

    def pulled(fn):
        """`fn`'s gradient in the parameters under the loss's cotangent the draw holds."""
        return jax.jit(lambda params, x, one: with_gradients(fn)(params, x, one)[1])

    reference_grad, remat_grad = pulled(loss), pulled(remat)
    one = jnp.ones((), jnp.float32)

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed))
        x = jax.random.normal(keys[0], (REMAT_ROWS, REMAT_LENGTH, 64))
        return initialize(keys[1], x), x, one

    wide = layer.clone(dtype=jnp.float64)

    def truth(params, x, one):
        # The float64 layer's rule is the portable math, the one a float64 call takes.
        return with_gradients(lambda params, x: jnp.sum(wide.apply(params, x) ** 2))(params, x, one)[1]

    assert_as_exact(remat_grad, reference_grad, draw, "remat policy gradient",
                    seeds=REMAT_SEEDS, truth_fn=jax.jit(truth))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("per_key", [False, True], ids=["per head", "per key dimension"])
@pytest.mark.parametrize("axis, split", [("data", (0,)), ("tensor", (2,))])
def test_the_port_keeps_the_kernel_contract_on_a_mesh(axis, split, per_key):
    """`fla_rule` over rows split two ways, or heads split two ways (each shard's key head with the
    value heads it serves), with a decay per head or per key dimension (Kimi's delta attention), runs
    per shard (`assert_runs_per_shard`): its output, final memory and gradients on par with one
    device's over the site's draws, and no operand moved between devices."""
    from jax.sharding import Mesh, PartitionSpec

    do = jax.random.normal(jax.random.split(jax.random.key(43), 6)[5], (2, 80, 4, 64))
    every = jnp.ones((do.shape[0], 4, 64, 64))

    def draw(seed):
        keys = jax.random.split(jax.random.key(43 + seed), 6)
        q = l2norm(jax.random.normal(keys[0], (2, 80, 2, 64)))
        k = l2norm(jax.random.normal(keys[1], q.shape))
        v = jax.random.normal(keys[2], (2, 80, 4, 64))
        g = -jnp.exp(jax.random.normal(keys[3], (*v.shape[:3], *(64,) * per_key)) - 3.0)
        return q, k, v, g, jax.nn.sigmoid(jax.random.normal(keys[4], v.shape[:3]))

    def repeated(*args):
        return recurrence(*args, jnp.zeros_like(every, args[0].dtype))

    def exact(*operands):
        return through(repeated, *widened((do, every)))(*operands)

    spec = PartitionSpec(*(axis if dim in split else None for dim in range(3)))
    mesh = Mesh(np.asarray(jax.devices()[:2]), (axis,))
    assert_runs_per_shard(through(fla_rule, do, every), draw, [spec] * 5, mesh,
                          f"fla rule split over {axis}, {'per key' if per_key else 'per head'}",
                          seeds=SHARDED_SEEDS[per_key], truth_fn=exact)


FLA_SHAPE = (1, 1024, 2, 4, 128)
"""The port's cell against fla's own: a row of 1024 tokens, two key heads each serving two value heads, 128
wide (Qwen3.5's gated delta net's head)."""

FLA_DTYPES = {"float32": (jnp.float32,) * 3, "mixed dtypes": (jnp.bfloat16, jnp.float32, jnp.bfloat16),
              "bfloat16": (jnp.bfloat16,) * 3}
"""The queries', keys' and values' dtypes of the port's cells against fla's own: fp32, whose products each
takes at least as exact as fla's one TF32 (`fla_gdn._precision`); mixed, which each runs in their common
dtype, fp32; and bf16, a 16-bit call as models train it, each product exact and summed in fp32 on both
sides, its exponentials each kernel's own (Triton's `exp2`), which no expression in XLA states (row
10947: the port's `chunk_bwd_dqkwg` 1.7 times its XLA expression's distance natively)."""


def the_port_is_as_exact_as_fla(per_key: bool, dtypes: str):
    """The rule on the port's kernels natively (`fla_rule`), a decay a head (fla_gdn) or a key dimension
    (fla_kda), its queries, keys and values in `FLA_DTYPES[dtypes]` (beta in the values'): its output, final
    memory and every operand's gradient on par from float64 with fla 0.5.2's own on the same operands
    (`fla_side`, in its own interpreter, in their common dtype), check 1, the float64 token recurrence the
    truth, at `FLA_SHAPE`. A GPU cell (tests/test_gpu_recurrence.py), failed where its session names no fla
    (`DEW_FLA_PYTHON`, `fla_side`): a GPU flow reads a skip as no failure, so a missing reference would leave
    this proof unrun and the flow green."""
    batch, length, key_heads, value_heads, width = FLA_SHAPE
    kinds = FLA_DTYPES[dtypes]
    common = jnp.result_type(*kinds)

    def draw(seed):
        q, k, v, g, beta, h0, do, dht = support.delta_operands(
            seed, batch, length, key_heads, value_heads, width, width, per_key=per_key)
        return (q.astype(kinds[0]), k.astype(kinds[1]), v.astype(kinds[2]), g, beta.astype(kinds[2]), h0,
                do.astype(common), dht)

    def port(q, k, v, g, beta, h0, do, dht):
        return through(fla_rule, do, dht)(q, k, v, g, beta, h0)

    @as_given
    def fla(*inputs):
        # fla's own run on the host, each result in the port's result dtype.
        shapes = jax.eval_shape(port, *inputs)
        return tuple(np.asarray(x, s.dtype)
                     for x, s in zip(fla_side(inputs, None, common), shapes, strict=True))

    def truth(q, k, v, g, beta, h0, do, dht):
        return through(recurrence, do, dht)(q, k, v, g, beta, h0)

    assert_as_exact(port, fla, draw, f"the port ({'kda' if per_key else 'gdn'}, {dtypes}) against fla's own",
                    seeds=FEWEST_SEEDS, truth_fn=truth)


def _lowered_dot(product, default: str) -> list:
    """A one-dot Pallas kernel over fp32 operands lowered for an sm80 on this CPU, under the global
    matmul precision `default`: the input precision of each dot of its Triton IR."""
    from jax.experimental import pallas as pl
    from jax.interpreters import mlir
    from jax.sharding import Mesh
    from jaxlib.mlir import ir
    from jaxlib.triton import dialect

    from dew.nn.kernels.generation import assumed, gpu_mesh

    def kernel(a_ref, b_ref, o_ref):
        o_ref[...] = product(a_ref[...], b_ref[...])

    def call(a, b):
        return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((32, 32), jnp.float32))(a, b)

    operand = jax.ShapeDtypeStruct((32, 32), jnp.float32)
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm80")
    with assumed("sm80"), jax.sharding.use_abstract_mesh(mesh), jax.default_matmul_precision(default):
        lowered = jax.jit(call).trace(operand, operand).lower(lowering_platforms=("cuda",))

    precisions = []

    def visit(operation):
        if operation.name == "tt.dot":
            precision = ir.IntegerAttr(operation.attributes["inputPrecision"]).value
            precisions.append(dialect.InputPrecision(precision))
        return ir.WalkResult.ADVANCE

    # Triton IR parses only in a context with Triton's dialect, which JAX's own MLIR bindings register; its
    # operations walked as `dew.training._lowering` walks a program's (MLIR's `Operation.walk`).
    context = mlir.make_ir_context()
    dialect.register_dialect(context)
    with context:
        for call in triton_calls(lowered):
            ir.Module.parse(call.ir).operation.walk(visit, ir.WalkOrder.PRE_ORDER)
    return precisions


