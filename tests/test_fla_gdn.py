"""The fla port's kernels (dew.nn.kernels.fla_gdn) against their math in XLA.

Host tests interpret the kernels: they hold the block specs, the grids and each kernel's formulation
to the XLA expression of the same fla kernel with the same dtypes. Triton's own arithmetic and the
speed against fla's kernels are the GPU tier's.
"""


import functools
import logging
from collections.abc import Callable

import fla_gdn_support as support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from delta_rule_support import fla_side, recurrence, through
from flax import linen as nn
from generation_support import lowers
from kernel_compile import lowered_for
from port_support import row_names_port
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, equations, widened, with_gradients
from sharded import assert_runs_per_shard

from dew.nn.kernels import (
    chunked_launch,
    compiling,
    fla_gdn,
    fla_kda,
    generation,
    mamba_ssd,
    recurrence_chunk,
    refusals,
    tuning,
)
from dew.nn.kernels.recurrence_chunk import fla_rule
from dew.nn.linear import GatedDeltaNet
from dew.nn.precision import l2norm

pytestmark = pytest.mark.kernel

SHARDED_SEEDS = {False: 64, True: 8}
"""The per-shard contract's declared draws (check 1, `sharded.assert_runs_per_shard`) with a decay per
head and per key dimension, sized by `seeds_for`: the fewest for which one device compared with itself
resolves the factor."""


def drawn_keys(stream: int, seed: int, count: int):
    """`count` keys of `seed`'s own stream among a site's (`stream`), keyed by the whole seed, as check 1's
    sizing needs (`seeds_for`)."""
    return jax.random.split(jax.random.fold_in(jax.random.key(stream), seed), count)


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
    initialized = jax.jit(layer.init)

    def draw(seed):
        keys = drawn_keys(23, seed, 3)
        x = jax.random.normal(keys[0], (2, 72, 64)).astype(dtype)
        with row_names_port("gated_delta_rule", "fla", port=False):
            params = nn.unbox(initialized(keys[1], x))
        return params, x, jax.random.normal(keys[2], x.shape).astype(dtype)

    def on(module, *, port: bool):
        def applied(params, x):
            with row_names_port("gated_delta_rule", "fla", port=port):
                return module.apply(params, x)
        return with_gradients(applied)

    port, reference = on(layer, port=True), on(layer, port=False)
    sample = draw(0)
    def laid(fn):
        return jax.tree.map(lambda x: (x.shape, x.dtype), jax.eval_shape(fn, *sample))

    shapes = laid(port)
    assert shapes[0][1] == dtype
    assert shapes == laid(reference)
    label = f"a gated delta net on fla against it on xla, {jnp.dtype(dtype).name}"
    assert_as_exact(port, reference, draw, label, seeds=128 if dtype == jnp.float32 else 64,
                    truth_fn=on(wide, port=False))


@pytest.mark.parametrize(("per_key", "dtype", "precision", "forms", "bound", "form"), [
    (False, jnp.bfloat16, "default", "fast", None, "fp32"),
    (False, jnp.float32, "default", "fast", None, "fp32"),
    (False, jnp.float32, "highest", "fast", None, "compensated"),
    (True, jnp.bfloat16, "default", "fast", None, "fp32"),
    (True, jnp.float32, "default", "fast", None, "fp32"),
    (True, jnp.float32, "highest", "fast", None, "compensated"),
    (True, jnp.float32, "highest", "fast", -5.0, "float64"),
    (True, jnp.bfloat16, "default", "accurate", -5.0, "float64"),
    (True, jnp.bfloat16, "default", "accurate", None, "float64"),
    (True, jnp.float32, "default", "accurate", None, "compensated")],
    ids=["gated delta rule bf16", "gated delta rule fp32 rounded", "gated delta rule fp32 whole",
         "kimi delta attention bf16", "kimi delta attention fp32 rounded", "kimi delta attention fp32 whole",
         "kimi delta attention fp32 whole bounded", "kimi delta attention bf16 accurate bounded",
         "kimi delta attention bf16 accurate", "kimi delta attention fp32 accurate"])
def test_a_port_call_reads_its_decay_prefix_in_the_templates_words_and_form(per_key, dtype, precision, forms,
                                                                            bound, form):
    """A port call's training (`fla_rule`'s forward and reverse) on an A100 cumulates its decay's prefix in
    the words the template's rule gives its call (`fla_gdn.prefix_limbs`, `mainloop.prefix_limbs`): one,
    fla's, where it takes the run's fast forms' numbers (`recurrence_chunk.fast_rounding`: a 16-bit call's
    under the fast forms, an fp32 call's at the default precision, its products TF32 as fla's), where a
    layer's decay bound holds a chunk's prefix (Kimi delta attention's -5 a token) or where a 16-bit call's
    decays a key dimension are clamped; two, compensated, for an fp32 call's unbounded decays its run keeps
    whole. Where it takes the fast forms' numbers its one word is summed and scaled in fp32 as fla's, no
    float64 value in its launch (row 19562), and its decays are each one fp32 exponent of the prefix's
    differences, no launch reading a low part (`g_lo`); under the accurate forms, or at 'highest', its one
    word is summed in float64 and rounded once, and every launch reading the prefix reads its words
    separated, one word's too, as the template's (`mainloop.Call.plain_decays`; row 17525)."""
    from dew.nn import programs
    from dew.nn.numerics import Numerics

    q, k, v, g, beta, *_ = support.delta_operands(0, 1, 64, 1, 1, 64, 64, dtype, per_key=per_key)

    def loss(*operands):
        out, final = fla_rule(*operands, decay_bound=bound)
        return jnp.sum(out.astype(jnp.float32)) + jnp.sum(final)

    with (generation.assumed("sm80"), generation.run_precision(Numerics(forms=forms)),
          jax.default_matmul_precision(precision), tuning.seen() as launches):
        traced = jax.make_jaxpr(jax.grad(loss, argnums=tuple(range(5))))(q, k, v, g, beta)
    cumulated = [launch.arguments.arguments for launch in launches
                 if isinstance(launch.op, chunked_launch.ChunkLocalCumsum)
                 and launch.arguments.arguments["form"] != "reverse"]
    assert [held["form"] for held in cumulated] == [form], cumulated
    walked = list(equations(traced.jaxpr))
    sums = [launch for launch in walked if launch.primitive in programs.NATIVE_KERNELS
            and "cumulated" in str(launch.params.get("name_and_src_info", launch.params.get("name")))]
    # Each value's kind as its abstract value prints it, `float64[64]`'s `float64`.
    widths = {str(var.aval).split("[")[0] for launch in sums for each in equations(launch.params["jaxpr"])
              for var in each.outvars}
    assert widths, sorted({str(each.params.get("name_and_src_info", each.primitive.name)) for each in walked
                           if each.primitive in programs.NATIVE_KERNELS})
    assert ("float64" in widths) == (form != "fp32"), widths
    lows = [launch.arguments.arguments["g_lo"] for launch in launches if "g_lo" in launch.arguments.arguments]
    assert lows and all((low is not None) == (form != "fp32") for low in lows), [each.op for each in launches]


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

    assert_as_exact(fla_rule, from_zero(theirs), draw, label, seeds=FEWEST_SEEDS,
                    truth_fn=from_zero(recurrence))


@pytest.mark.parametrize("module", [fla_gdn, fla_kda, mamba_ssd], ids=["gated delta", "kimi delta", "mamba2"])
def test_each_of_a_ports_launches_steps_past_each_config_a_compile_refused_then_keeps_its_last(module):
    """Each launch a port's training step makes (`support.rule_launches`), refused at each config its
    derivation offers in turn as a compile finding a kernel of it spilling refuses one
    (`refusals.refuse_launch`): it offers each of its relief in turn (`tuning.Relieved.relief`) and, every one
    refused, its last again, kept (`keeps`), so no program is relowered to launch a refused config again (row
    16594: the ports' launches read no refusal, each compile relowering the whole step past a spill it
    launched again)."""
    with refusals.scope():
        for ba in support.rule_launches(module):
            op, offered = ba.op, []
            while (config := op.remaining(ba)) not in offered:
                offered.append(config)
                refusals.refuse_launch(op, ba, config, {op.NAME})
            assert op.keeps(ba, config), (op, offered)
            assert len(offered) == len(op.relief(ba, offered[0])) and config == offered[-1], (op, offered)


@lowers("sm90")
def test_an_fp32_gated_delta_rules_training_on_the_port_compiles_for_an_h100_taking_each_refusal(caplog):
    """A gated delta rule's fp32 training step on the port, compiled for a compile-only H100 through the
    compile that refuses a launch whose kernel spills (`compiling.compiled`): each refusal is taken, the
    program relowered past it launching another config, none again (row 16594: its fp32 launches spilled at
    their picks and a relowering launched them again, "did not take", at every compile of a step)."""
    both, operands = support.port_training(fla_gdn, jnp.float32, interpret=False)
    lower = functools.partial(lowered_for, both, operands, "sm90")
    caplog.set_level(logging.WARNING)
    with refusals.scope():
        compiling.compiled(lower(), relower=lower)
        misses = refusals.misses()
    untaken = [record.getMessage() for record in caplog.records if "did not take" in record.getMessage()]
    assert misses and not untaken, (misses, untaken)


REMAT_ROWS, REMAT_LENGTH = 4, 256
"""Each remat draw's rows and tokens: at one row of 64 with the parameters held fixed, the reference
compared with itself did not resolve within 512 seeds on an A100 (`in_proj_b`'s and the norm's
gradients, a few sums over one draw's few tokens); with fresh parameters a draw, one row of 64 took
512 seeds, two of 128 took 256, and four of 256 take 64, as eight of 512 do."""

REMAT_SEEDS = 64
"""Each remat policy's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` on an
A100 (2026-10-21), where the policies' programs differ: the fewest for which the layer's gradient
without remat compared with itself resolves the factor in every leaf, truth the float64 layer's
gradient. The policies share that reference, the draw and the truth, so one sizing gives both."""


@pytest.mark.parametrize("policy", [{"recompute": ("delta_memory",)},
                                    {"save": ("context", "delta_decay", "delta_inverse")}])
def test_a_remat_policy_changes_no_gradient(policy):
    """A block's remat policy over the port's named residuals (`residuals.RESIDUALS`):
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

    rung = remat_policy(policy)
    if rung.recompute:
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
    """The native port and, for bf16, Rime, under per-head or per-key decay. With queries, keys and
    values in `FLA_DTYPES[dtypes]` (beta in the values' dtype), each rule's output, final
    memory and every operand's gradient on par from float64 with fla 0.5.2's own on the same operands
    (`fla_side`, in its own interpreter, in their common dtype), check 1, the float64 token recurrence the
    truth, at `FLA_SHAPE`. A GPU cell (tests/test_gpu_recurrence.py), failed where its session names no fla
    (`DEW_FLA_PYTHON`, `fla_side`): a GPU flow reads a skip as no failure, so a missing reference would leave
    this proof unrun and the flow green."""
    from dew.nn.kernels import rime_delta

    batch, length, key_heads, value_heads, width = FLA_SHAPE
    kinds = FLA_DTYPES[dtypes]
    common = jnp.result_type(*kinds)
    rules: dict[str, Callable] = {"port": fla_rule}
    if common == jnp.bfloat16:
        rules["rime"] = functools.partial(rime_delta.local_rule, scale=width ** -0.5)

    def draw(seed):
        q, k, v, g, beta, h0, do, dht = support.delta_operands(
            seed, batch, length, key_heads, value_heads, width, width, per_key=per_key)
        return (q.astype(kinds[0]), k.astype(kinds[1]), v.astype(kinds[2]), g, beta.astype(kinds[2]), h0,
                do.astype(common), dht)

    def step(q, k, v, g, beta, h0, do, dht):
        return {name: through(run, do, dht)(q, k, v, g, beta, h0) for name, run in rules.items()}

    @as_given
    def fla(*inputs):
        # Run FLA once on the same draw for every implementation.
        shapes = jax.eval_shape(step, *inputs)
        values = fla_side(inputs, None, common)
        return {name: tuple(np.asarray(x, s.dtype) for x, s in zip(values, output, strict=True))
                for name, output in shapes.items()}

    def truth(q, k, v, g, beta, h0, do, dht):
        return dict.fromkeys(rules, through(recurrence, do, dht)(q, k, v, g, beta, h0))

    family = 'kda' if per_key else 'gdn'
    assert_as_exact(step, fla, draw, f"native {family} ({dtypes}) against FLA",
                    seeds=FEWEST_SEEDS, truth_fn=truth)


