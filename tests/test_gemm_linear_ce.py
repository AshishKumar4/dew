"""The LM head's fused loss on Rime's launches (`dew.nn.kernels.linear_ce`, `LINEAR_CE_OP`), the kernel arm of
`dew.objectives.lm.chunked`: its gate, its terms and stored logits, and its compile at production heads (rows
6103, 12136, 12457)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import lowers
from jax.sharding import PartitionSpec
from kernel_compile import Expected, lowered_for
from reference_error import as_given, assert_as_exact, assert_rows_near

from dew.nn.kernels import generation, linear_ce, selection
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.precision import rounded_to
from dew.nn.protocols import OutputTable
from dew.objectives.lm import chunked

LAUNCHES = frozenset({"linear_ce", "linear_ce_merge"})
"""Rime's fused loss's launches, by their composites' names: each vocabulary tile's terms, then their
merge."""


def test_a_heads_terms_beyond_rimes_loss_refuse_its_pin_and_its_predictions_take_it():
    """`LINEAR_CE_OP`'s one gate on a head's form (`chunked._head_form`; rows 12136, 12457, 20126): a head's
    predictions take Rime's fused loss (its launch's `best`, each row's first column at its maximum), its
    loss, log partitions and predictions the chunked XLA program's for a head of exact logits; an excluded
    column, a temperature, a column scale or a soft cap, which Rime's loss computes none of, is reported
    refused under `terms` unnamed, the XLA program running it (`linear_ce._preferred` prefers it for an fp32
    head alone), and refuses a `linear_ce='rime'` pin under `terms` in the tiled loss, the default whole
    head's gradient (`chunked._whole_head_terms`) and the fused head loss (`chunked._fused_terms`) alike, as
    an fp32 head does under `dtype`; a biased tiled head takes its bias forward and back (row 20139; its
    gradients' check 1, `test_a_biased_bf16_heads_gradients_hold_check_1`)."""
    x, w, t = _drawn_head(12136, 64, 64, 128)
    scale = jnp.asarray(np.random.default_rng(12136).uniform(0.8, 1.2, size=(128,)), jnp.float32)
    head = OutputTable(w, vocab_major=True, precision=chunked.BF16)

    def loss(head, x=x, tile=(64, 64), **kwargs):
        return chunked.chunked_cross_entropy(x, head, t, chunks=2, tile=tile, **kwargs)

    def whole_gradient(head, **kwargs):
        return jax.grad(lambda x: jnp.sum(loss(head, x=x, tile=None, **kwargs)[0]))(x)

    def fused(head, **kwargs):
        return chunked.fused_head_loss(x, head, t, jnp.ones(t.shape, jnp.float32), tile=(64, 64), **kwargs)

    with generation.assumed("sm90"), generation.chosen(linear_ce="xla"):
        want = loss(head, predict=True)
    with generation.assumed("sm90"), generation.chosen(linear_ce="rime"), generation.routes() as seen:
        got = loss(head, predict=True)
    assert [route.kernel for route in seen if route.choice == generation.Choice.LINEAR_CE] == ["rime"], seen
    assert_rows_near(got[0], want[0], "a predicting head's losses", scaled=1e-5)
    assert_rows_near(got[2], want[2], "a predicting head's log partitions", scaled=1e-5)
    assert np.array_equal(np.asarray(got[1]), np.asarray(want[1])), (got[1], want[1])

    for name, terms, kwargs in [
        ("excluded column", head, {"excluded": 0}),
        ("temperature", head, {"temperature": 2.0}),
        ("column scale", OutputTable(w, vocab_major=True, scale=scale, precision=chunked.BF16), {}),
        ("soft cap", OutputTable(w, vocab_major=True, softcap=20.0, precision=chunked.BF16), {}),
    ]:
        with generation.assumed("sm90"), generation.routes() as unnamed:
            jax.eval_shape(functools.partial(loss, terms, predict=False, **kwargs))
        found = {(route.kernel, route.preferred, None if route.refusal is None else route.refusal.code)
                 for route in unnamed if route.choice == generation.Choice.LINEAR_CE}
        assert found == {("xla", "rime", "terms")}, (name, found)
        for way in (loss, whole_gradient, fused):
            with (generation.assumed("sm90"), generation.chosen(linear_ce="rime"),
                  pytest.raises(selection.KernelRefused) as refused):
                way(terms, predict=False, **kwargs)
            assert refused.value.first.code == "terms", (name, way.__name__, refused.value)
    # A biased tiled head takes its bias forward and back: a pin of Rime refuses neither.
    bias = jnp.asarray(np.random.default_rng(20126).standard_normal(128) * 0.25, jnp.float32)
    biased = OutputTable(w, vocab_major=True, bias=bias, precision=chunked.BF16)
    with generation.assumed("sm90"), generation.chosen(linear_ce="rime"), generation.routes() as taken:
        jax.eval_shape(jax.grad(lambda x: jnp.sum(loss(biased, x=x, predict=False)[0])), x)
    assert [route.kernel for route in taken if route.choice == generation.Choice.LINEAR_CE] == ["rime"], taken
    wide = OutputTable(w.astype(jnp.float32), vocab_major=True)
    with (generation.assumed("sm90"), generation.chosen(linear_ce="rime"),
          pytest.raises(selection.KernelRefused) as refused):
        loss(wide, x=x.astype(jnp.float32), predict=False)
    assert refused.value.first.code == "dtype", refused.value

    # Unnamed, a bf16 head takes Rime's launches on a GPU, and on a host chunked XLA.
    def bf16_loss(x, w, t):
        return chunked.chunked_cross_entropy(x, OutputTable(w, vocab_major=True, precision=chunked.BF16), t,
                                             chunks=2, tile=(64, 64), predict=False)

    with generation.assumed("sm90"), generation.routes() as taken:
        jax.eval_shape(bf16_loss, x, w, t)
    assert any(r.choice == "linear_ce" and r.kernel == "rime" for r in taken), taken
    with generation.routes() as hosted:
        jax.eval_shape(bf16_loss, x, w, t)
    assert not any(r.choice == "linear_ce" and r.kernel == "rime" for r in hosted), hosted


@pytest.mark.parametrize("gpu", [pytest.param("sm80", marks=lowers("sm80")),
                                 pytest.param("sm90", marks=lowers("sm90")),
                                 pytest.param("sm100", marks=lowers("sm100"))])
@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_cross_entropy_compiles_on_rimes_launches(gpu: str, with_bias: bool):
    """`chunked.chunked_cross_entropy(..., predict=False)` on a compile-only sm80, sm90 and sm100, biased or
    not: its fused loss is Rime's two launches, each vocabulary tile's terms then their merge (rows 6103,
    12136), and the step compiles."""
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((256,), jnp.int32)
    b = jax.ShapeDtypeStruct((512,), jnp.float32)

    def fn(a, weight, targets, *bias):
        loss, _, _ = chunked.chunked_cross_entropy(
            a, OutputTable(weight, vocab_major=True, bias=bias[0] if bias else None, precision=chunked.BF16),
            targets, chunks=2, tile=(256, 256), predict=False)
        return loss

    with generation.chosen(linear_ce="rime"):
        lowered = lowered_for(fn, (x, w, t, *((b,) if with_bias else ())), gpu)
    assert {call.name.split("__")[0] for call in kernel_calls(lowered)} >= LAUNCHES, kernel_calls(lowered)
    lowered.compile()


@pytest.mark.parametrize("axes", [(("data", 2),), (("data", 2), ("tensor", 2))],
                         ids=["rows", "rows and tensor"])
def test_a_meshs_fused_loss_runs_each_devices_rows_and_refuses_a_head_split_otherwise(axes):
    """A head's fused loss on a compile-only sm100 mesh (rows 20042, 20044): over `(data,)` Rime's launches
    run on each device's rows beside the whole head; over `(data, tensor)` `chunked`'s shard map splits the
    vocabulary across `tensor` (`_vocabulary_split`) and runs Rime's launches on each shard, while a direct
    `fused_linear_ce` call outside a shard map still refuses Rime under `sharding` (`_head_plan` None), no
    Rime composite left to the partitioner."""
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((256,), jnp.int32)
    rows = PartitionSpec("data")
    with generation.routes() as routes:
        lowered = lowered_for(_bf16_loss, (x, w, t), "sm100", Expected(axes, (rows, None, rows), frozenset()))
    _assert_each_devices_rows_or_refused(routes, lowered, rows=128,
                                         head=(512, 256) if len(axes) == 1 else (256, 256))
    if len(axes) > 1:
        def direct(a, weight, targets):
            return linear_ce.fused_linear_ce(a, weight, targets, precision=linear_ce.BF16_HEAD,
                                             form=linear_ce.HeadForm())

        with generation.routes() as direct_routes:
            direct_lowered = lowered_for(direct, (x, w, t), "sm100",
                                         Expected(axes, (rows, None, rows), frozenset()))
        _assert_each_devices_rows_or_refused(direct_routes, direct_lowered, rows=None)


def test_a_heads_backward_probe_asks_its_operands_where_they_lie():
    """Whether a bf16 head's gradients take Rime's GEMMs (`linear_ce.takes_head_gradients`) is asked of its
    states and table where they lie (row 20060): under an Explicit mesh splitting the head's contraction,
    which no device's fused loss holds a whole logit of (`_head_plan`), the probe refuses as the forward's
    route does, where stand-ins of no placement took Rime's launch the forward never ran."""
    from jax.sharding import AxisType, NamedSharding

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,),
                         devices=generation.compile_only_gpus("sm100", 2, 2**34))
    features = NamedSharding(mesh, PartitionSpec(None, "data"))
    states = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=features)
    table = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16, sharding=features)
    targets = jax.ShapeDtypeStruct((256,), jnp.int32, sharding=NamedSharding(mesh, PartitionSpec()))
    with generation.assumed("sm100"), jax.set_mesh(mesh):
        plain = linear_ce.HeadForm()
        forward = linear_ce._route(states, table, targets, None, precision=linear_ce.BF16_HEAD, logits=False,
                                   best=False, plan=linear_ce._head_plan(states, table, targets, None),
                                   form=plain).kernel
        probed = linear_ce.takes_head_gradients(states, table, targets, None, dtype=jnp.bfloat16,
                                                precision=linear_ce.BF16_HEAD, form=plain)
    assert forward == "xla" and not probed, (forward, probed)



@pytest.mark.parametrize("split", ["rows", "vocabulary"])
def test_an_explicit_meshs_loss_runs_rimes_launches_beside_the_whole_head(split):
    """The public chunked loss of a bf16 head over an Explicit mesh, its vocabulary one tile (row 20076): the
    plan the selector admits is the one its launches run (`linear_ce._head_plan`), 128 rows a launch (each
    device's where the mesh splits the rows, a chunk's of every row where it splits the vocabulary, whose
    table the loss reads whole) beside the whole head on each device either way."""
    from jax.sharding import AxisType, NamedSharding

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,),
                         devices=generation.compile_only_gpus("sm100", 2, 2**34))
    rows, whole = (PartitionSpec("data"), PartitionSpec()) if split == "rows" else (PartitionSpec(),
                                                                                     PartitionSpec("data"))
    given = (jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=NamedSharding(mesh, rows)),
             jax.ShapeDtypeStruct((512, 256), jnp.bfloat16, sharding=NamedSharding(mesh, whole)),
             jax.ShapeDtypeStruct((256,), jnp.int32, sharding=NamedSharding(mesh, rows)))
    with generation.assumed("sm100"), jax.set_mesh(mesh), generation.routes() as routes:
        lowered = jax.jit(functools.partial(_bf16_loss, tile=(256, 512))).trace(*given).lower(
            lowering_platforms=("cuda",))
    _assert_each_devices_rows_or_refused(routes, lowered, rows=128, head=(512, 256))


@pytest.mark.parametrize("tile", [(64, 512), None], ids=["tiled", "whole"])
def test_a_vocabulary_split_heads_fused_loss_and_gradients_take_rimes_launches(tile):
    """A bf16 head whose vocabulary a two-device FSDP mesh splits (`chunked._vocabulary_split`, row 20044),
    tiled or whole: each device runs Rime's fused `linear_ce` + `linear_ce_merge` on its own vocabulary shard
    (plus `head_tile_gradients` GEMMs on the tiled backward) and merges `(peak, mass, rest)` across devices;
    both `linear_ce='rime'` pinning and executed forward/backward outputs match XLA and float64 reference."""
    from jax.sharding import NamedSharding

    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=2).build(generation.compile_only_gpus("sm100", 2, 2**34))
    split = NamedSharding(mesh, PartitionSpec("fsdp"))
    given = (jax.ShapeDtypeStruct((2, 64, 256), jnp.bfloat16, sharding=split),
             jax.ShapeDtypeStruct((4096, 256), jnp.bfloat16, sharding=split),
             jax.ShapeDtypeStruct((2, 64), jnp.int32, sharding=split))
    summed = functools.partial(lambda *operands, tile: jnp.sum(_bf16_loss(*operands, tile=tile)), tile=tile)
    traced = jax.jit(jax.grad(summed, (0, 1))).trace
    with generation.assumed("sm100"), jax.set_mesh(mesh), generation.routes() as routes:
        lowered = traced(*given).lower(lowering_platforms=("cuda",))
    _assert_each_devices_rows_or_refused(routes, lowered, rows=128, head=(2048, 256))
    with generation.assumed("sm100"), jax.set_mesh(mesh), generation.chosen(linear_ce="rime"):
        pinned = traced(*given).lower(lowering_platforms=("cuda",))
    expected_calls = LAUNCHES | ({"gemm"} if tile is not None else set())
    assert {call.name.split("__")[0] for call in kernel_calls(pinned)} >= expected_calls, kernel_calls(pinned)

    # Execute on a 2-device CPU FSDP mesh and check forward loss, log Z, predictions, and gradients
    # (including column bias on the tiled path) against the chunked XLA path.
    cpu_mesh = MeshSpec(fsdp=2).build(jax.devices("cpu")[:2])
    cpu_split = NamedSharding(cpu_mesh, PartitionSpec("fsdp"))
    rng = np.random.default_rng(20044)
    x = jax.device_put(jnp.asarray(rng.integers(-4, 5, (2, 16, 64)) / 8, jnp.bfloat16), cpu_split)
    w = jax.device_put(jnp.asarray(rng.integers(-4, 5, (256, 64)) / 8, jnp.bfloat16), cpu_split)
    b = (jax.device_put(jnp.asarray(rng.standard_normal((256,)) / 4, jnp.float32), cpu_split)
         if tile is not None else None)
    t = jax.device_put(jnp.asarray(rng.integers(0, 256, (2, 16)), jnp.int32), cpu_split)

    def run(mode: str):
        def loss_fn(a, wt, bias):
            losses, pred, log_z = chunked.chunked_cross_entropy(
                a, OutputTable(wt, bias=bias, vocab_major=True, precision=chunked.BF16), t,
                chunks=2, tile=(16, 64) if tile is not None else None, predict=True)
            return jnp.sum(losses), (losses, pred, log_z)

        with generation.assumed("sm100"), jax.set_mesh(cpu_mesh), generation.chosen(linear_ce=mode):
            return jax.jit(jax.value_and_grad(loss_fn, (0, 1, 2) if b is not None else (0, 1),
                                              has_aux=True))(x, w, b)

    (_, (got_l, got_p, got_z)), got_g = run("rime")
    (_, (want_l, want_p, want_z)), want_g = run("xla")
    assert_rows_near(np.asarray(got_l, np.float64), np.asarray(want_l, np.float64),
                     f"vocab-split {tile} loss", scaled=1e-4)
    assert_rows_near(np.asarray(got_z, np.float64), np.asarray(want_z, np.float64),
                     f"vocab-split {tile} log_z", scaled=1e-4)
    assert np.array_equal(np.asarray(got_p), np.asarray(want_p)), (got_p, want_p)
    for idx, (g_r, g_x) in enumerate(zip(got_g, want_g, strict=True)):
        a_r, a_x = np.asarray(g_r, np.float64), np.asarray(g_x, np.float64)
        assert_rows_near(a_r.reshape(-1, a_r.shape[-1]), a_x.reshape(-1, a_x.shape[-1]),
                         f"vocab-split {tile} grad[{idx}]", scaled=1e-3)


def _bf16_loss(a, weight, targets, *, tile=(256, 256)):
    """The public chunked loss of a bf16 head of `weight` `[vocab, features]` over `a`'s rows in two chunks of
    `tile` `(rows, vocabulary)`."""
    loss, _, _ = chunked.chunked_cross_entropy(
        a, OutputTable(weight, vocab_major=True, precision=chunked.BF16), targets, chunks=2, tile=tile,
        predict=False)
    return loss


def _assert_each_devices_rows_or_refused(routes, lowered, *, rows: int | None,
                                         head: tuple[int, int] | None = None) -> None:
    """Where `rows`, the fused loss's route takes Rime and a launch of a vocabulary tile's terms reads that
    many rows of one device's (and `head`, its matrix, where given); else no Rime launch of the head is
    compiled, its fused loss reported refused under `sharding`."""
    found = {(route.kernel, None if route.refusal is None else route.refusal.code) for route in routes
             if route.choice == generation.Choice.LINEAR_CE}
    calls = kernel_calls(lowered)
    if rows is not None:
        assert found == {("rime", None)}, found
        assert any(call.name.split("__")[0] == "linear_ce" and (rows, 256) in call.operands
                   and (head is None or head in call.operands) for call in calls), calls
    else:
        assert found == {("xla", "sharding")}, found
        assert not {call.name.split("__")[0] for call in calls} & LAUNCHES, calls

def _eighths(keys, tokens: int, features: int, vocab: int) -> tuple[jax.Array, jax.Array]:
    """A bf16 head's states `[tokens, features]` and matrix `[vocab, features]` of eighths, drawn at `keys`'
    first two: every product's sum exact in any order."""
    states, table = (jnp.round(jax.random.normal(key, shape, jnp.float32) * 8) / 8
                     for key, shape in ((keys[0], (tokens, features)), (keys[1], (vocab, features))))
    return states.astype(jnp.bfloat16), table.astype(jnp.bfloat16)


def _drawn_head(seed, tokens: int, features: int, vocab: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`_eighths` at `seed` and each token's target column."""
    keys = jax.random.split(jax.random.key(seed), 3)
    return *_eighths(keys, tokens, features, vocab), jax.random.randint(keys[2], (tokens,), 0, vocab)


@pytest.mark.parametrize("gpu", ["sm90", "sm100"])
@pytest.mark.parametrize("vocab", [97, 256], ids=["padded", "whole"])
def test_a_bf16_heads_terms_and_stored_logits_from_one_launch_hold_check_1(vocab, gpu):
    """A bf16 head's logits over a chunk of tokens and its rows' terms from the one launch that stores them
    (`linear_ce.head_terms`: `rime.linear_ce`'s `store_logits`, then its merge), on par with XLA's bf16 head
    (check 1) against the float64 head whose logits round to bf16 (`rounded_to`): the logits as stored, each
    token's loss and log partition, and the share of its row's mass off its target, over a vocabulary its
    tiles pad and one they hold whole. Operands of eighths, so every product's sum is exact in any order."""
    draw = functools.partial(_drawn_head, tokens=96, features=64, vocab=vocab)

    def fused(states, table, targets):
        with generation.assumed(gpu), generation.chosen(linear_ce="rime"):
            terms = linear_ce.head_terms(states, table, targets, best=False, precision=linear_ce.BF16_HEAD,
                                         form=linear_ce.HeadForm())
        assert terms is not None
        loss, peak, mass, rest, _, logits = terms
        return logits.astype(jnp.float32), loss, peak + jnp.log(mass), rest / mass

    def terms(logits, targets):
        partition = jax.nn.logsumexp(logits, axis=-1)
        picked = jnp.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
        return logits, partition - picked, partition, 1 - jnp.exp(picked - partition)

    def whole(states, table, targets):
        return terms(OutputTable(table, vocab_major=True, precision=chunked.BF16).logits(states), targets)

    def truth(states, table, targets):
        product = jnp.einsum("td,vd->tv", states.astype(jnp.float64), table.astype(jnp.float64))
        return terms(rounded_to(product, jnp.bfloat16), targets)

    assert_as_exact(jax.jit(fused), jax.jit(whole), draw, "bf16 head's terms and stored logits", seeds=32,
                    truth_fn=as_given(truth))


def test_a_wide_heads_whole_loss_keeps_its_fp32_logits_where_rime_takes_a_bf16_heads():
    """A wide bf16 head (`OutputTable.wide`: its logits its products' fp32 sums) on a GPU whose fused loss
    takes a bf16 head's: its whole head's loss and gradients (`tile=None`, `chunked._whole_head_terms`) are
    XLA's own, the launch that stores its logits in bf16 refused it (`linear_ce.head_terms`, row 21692), and
    a pin of Rime's loss refused too."""
    states, table, targets = _drawn_head(21692, tokens=96, features=64, vocab=256)

    def loss(states, table):
        head = OutputTable(table, vocab_major=True, precision=chunked.BF16, wide=True)
        return jnp.sum(chunked.chunked_cross_entropy(states, head, targets, chunks=2, tile=None)[0])

    def run(**chosen):
        with generation.assumed("sm90"), generation.chosen(**chosen):
            return jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))(states, table)

    jax.tree.map(np.testing.assert_array_equal, run(), run(linear_ce="xla"))
    with pytest.raises(selection.KernelRefused) as refused:
        run(linear_ce="rime")
    assert refused.value.first.code == "terms", refused.value


@pytest.mark.parametrize("gpu", [pytest.param("sm90", marks=lowers("sm90")),
                                 pytest.param("sm100", marks=lowers("sm100"))])
def test_a_4b_heads_terms_compile_with_their_stored_logits(gpu: str):
    """`linear_ce.head_terms` at a 4B model's head (a 2048-token chunk of 2560 features into 151936 words,
    bf16) for a compile-only sm90 and sm100, its rows' predictions formed too: its one launch stores the
    chunk's logits at their own shape beside its row terms, and the program compiles."""
    terms = functools.partial(linear_ce.head_terms, best=True, precision=linear_ce.BF16_HEAD,
                              form=linear_ce.HeadForm())
    states = jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16)
    table = jax.ShapeDtypeStruct((151936, 2560), jnp.bfloat16)
    targets = jax.ShapeDtypeStruct((2048,), jnp.int32)

    with generation.assumed(gpu), generation.chosen(linear_ce="rime"):
        shapes = jax.eval_shape(terms, states, table, targets)
    assert shapes is not None and [each.shape for each in shapes] == [(2048,)] * 5 + [(2048, 151936)], shapes
    with generation.chosen(linear_ce="rime"):
        lowered = lowered_for(terms, (states, table, targets), gpu)
    assert {call.name.split("__")[0] for call in kernel_calls(lowered)} >= LAUNCHES, kernel_calls(lowered)
    lowered.compile()


def test_a_biased_bf16_heads_gradients_hold_check_1():
    """A biased bf16 head's gradients on Rime's launches (`linear_ce='rime'`, an sm90's launches as the
    composites' decomposition runs them; row 20139): its states', table's and bias's, on par with XLA's
    chunked head (check 1) against the float64 head whose logits round to bf16 before the bias, its bias's
    gradient each column's sum of the fp32 cotangent as XLA's (row 20147). Operands of eighths, so every
    product's sum is exact in any order."""
    def draw(seed):
        x, w, t = _drawn_head(seed, 64, 64, 128)
        return x, w, t, jnp.asarray(np.random.default_rng(seed).standard_normal(128) * 0.25, jnp.float32)

    def gradients(kernel):
        def run(x, w, t, bias):
            def summed(x, w, bias):
                head = OutputTable(w, vocab_major=True, bias=bias, precision=chunked.BF16)
                return jnp.sum(chunked.chunked_cross_entropy(x, head, t, chunks=2, tile=(64, 64),
                                                             predict=False)[0])

            with generation.assumed("sm90"), generation.chosen(linear_ce=kernel):
                return jax.grad(summed, argnums=(0, 1, 2))(x, w, bias)
        return run

    def truth(x, w, t, bias):
        x64, w64 = x.astype(jnp.float64), w.astype(jnp.float64)
        logits = rounded_to(x64 @ w64.T, jnp.bfloat16) + bias.astype(jnp.float64)
        cotangent = jax.nn.softmax(logits, axis=-1) - jax.nn.one_hot(t, logits.shape[-1], dtype=jnp.float64)
        return cotangent @ w64, cotangent.T @ x64, jnp.sum(cotangent, axis=0)

    assert_as_exact(jax.jit(gradients("rime")), jax.jit(gradients("xla")), draw,
                    "a biased bf16 head's gradients", seeds=16, truth_fn=as_given(truth))


def test_a_target_past_the_vocabulary_scores_its_partition_on_the_fused_loss():
    """A bf16 head's fused loss (`linear_ce='rime'`, an sm90's launches as the composites' decomposition runs
    them) over 97 words, a padded vocabulary, with some targets the padding id 97: each such token's loss its
    log partition, its target's logit zero (`categorical.label_logit`, the merge's `keep_oob_logsumexp`), not
    an infinite loss from the padded column past the vocabulary; on par with XLA's chunked loss (check 1)
    against the float64 head whose logits round to bf16. Operands of eighths, so every product's sum is exact
    in any order."""
    tokens, features, vocab = 96, 64, 97

    def draw(seed):
        hidden, table, targets = _drawn_head(seed, tokens, features, vocab)
        return hidden, table, targets.at[::7].set(vocab)

    def loss(kernel):
        def run(hidden, table, targets):
            head = OutputTable(table, vocab_major=True, precision=chunked.BF16)
            with generation.assumed("sm90"), generation.chosen(linear_ce=kernel):
                losses = chunked.chunked_cross_entropy(hidden, head, targets, 2, tile=(64, 64), predict=False)
            return losses[0]

        return run

    def truth(hidden, table, targets):
        product = jnp.einsum("td,vd->tv", hidden.astype(jnp.float64), table.astype(jnp.float64))
        logits = rounded_to(product, jnp.bfloat16)
        picked = jnp.take_along_axis(logits, jnp.minimum(targets, vocab - 1)[:, None], axis=-1)[:, 0]
        return jax.nn.logsumexp(logits, axis=-1) - jnp.where(targets < vocab, picked, 0.0)

    with generation.routes() as routes:
        jax.eval_shape(loss("rime"), *draw(0))
    assert [route.kernel for route in routes if route.choice == "linear_ce"] == ["rime"], routes
    assert_as_exact(jax.jit(loss("rime")), jax.jit(loss("xla")), draw, "bf16 head past its vocabulary",
                    seeds=32, truth_fn=as_given(truth))
