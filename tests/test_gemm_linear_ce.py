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
from kernel_compile import lowered_for
from reference_error import as_given, assert_as_exact, assert_rows_near

from dew.nn.kernels import generation, linear_ce
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.precision import rounded_to
from dew.nn.protocols import OutputTable
from dew.objectives.lm import chunked

LAUNCHES = frozenset({"linear_ce", "linear_ce_merge"})
"""Rime's fused loss's launches, by their composites' names: each vocabulary tile's terms, then their
merge."""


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
