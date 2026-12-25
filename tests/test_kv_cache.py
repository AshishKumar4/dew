"""The decode cache's storage keeps what attention reads from it.

What a store reads back is its format's own rounding of what was written, wherever a page table lays it; each
paged kernel reads a pool as attention reads the same rows gathered; and a pool nobody hands out refuses to
alias rows.
"""

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_store import ShapedAlike
from flax import linen as nn
from generation_support import INTERPRETS
from model_support import TINY_DECODER, allocated_cache
from reference_error import as_given, assert_as_exact, equations

from dew.layout import coordinates
from dew.nn import attention_masks, kv_cache, kv_formats
from dew.nn.attention import reference_attention, scaled_dot_product_attention
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.documents import cross_document_mask
from dew.nn.inputs import Admitted
from dew.nn.kernels import generation
from dew.nn.kernels.selection import decided
from dew.nn.kv_cache import PAGED, KVCache, KVSpec, KVStore, PagedCase, _gathered_attention, rime_paged
from dew.nn.mixers.attention import cached_documents
from dew.nn.paged_entries import GroupedRows, gather_pages

PAGED_DERIVATIVE_SEEDS = 8
"""Rime's paged decode's declared seeds, each width, window, softcap and sinks alike: sized 8 on an A100 and
on an H100 by paired `seeds_for`."""

SOFTCAP_PAGED_SEEDS = 8
"""The softcapped paged decode's declared draws (check 1)."""


def _over_spans(query, key, value, spans) -> jax.Array:
    """The reference path's attention of `query` `[B, Q, H, D]` over `spans`' keys
    (`attention_masks.dense`), each query seeing one at least."""
    return reference_attention(query, key, value, mask=attention_masks.dense(spans)[:, None])


def the_paged_decode_kernel_decodes_on_par_with_the_gathered_attention(width, softcap):
    """Compare values, gradients and query tangents for shared and reordered pages.
    Each width and cap owns one prepare. All four window/sink combinations use the same draw."""
    table = np.asarray([[2, 0], [0, 3]], np.int32)
    lengths = np.asarray([21, 32], np.int32)

    @ShapedAlike
    def draw(seed):
        keys = jax.random.split(jax.random.fold_in(jax.random.key(3 + width), seed), 5)
        q = jax.random.normal(keys[0], (2, 4, width), jnp.bfloat16)
        k = jax.random.normal(keys[1], (2, 4, 16, width), jnp.bfloat16)
        v = jax.random.normal(keys[2], k.shape, jnp.bfloat16)
        s = jax.random.normal(keys[3], (4,), jnp.float32)
        return q, k, v, s, jax.random.normal(keys[4], q.shape, jnp.bfloat16)

    def native(*args):
        return rime_paged(softcap)(*args)

    def gathered(q, k, v, table, lengths, starts, sinks):
        return _gathered_attention(q, k, v, table, lengths, starts, sinks, softcap=softcap)

    def wide(q, k, v, table, lengths, starts, sinks):
        return scaled_dot_product_attention(
            q[:, None], gather_pages(k, table, 1), gather_pages(v, table, 1),
            implementation="reference", key_value_seq_lengths=lengths, key_value_seq_starts=starts,
            softcap=softcap, sinks=sinks, precision=jax.lax.Precision.HIGHEST,
            force_fp32_for_softmax=False)[:, 0]

    def derivatives(form, windowed, sunk):
        def attend(q, k, v, s):
            starts = jnp.asarray([5, 17], jnp.int32) if windowed else None
            return form(q, k, v, table, lengths, starts, s if sunk else None)

        def loss(*inputs):
            out = attend(*inputs)
            wide = out if out.dtype == jnp.float64 else out.astype(jnp.float32)
            return jnp.sum(wide ** 2), out

        gradient = jax.grad(loss, argnums=(0, 1, 2, 3) if sunk else (0, 1, 2), has_aux=True)

        @jax.jit
        def run(q, k, v, s, direction):
            gradients, value = gradient(q, k, v, s)
            _, tangent = jax.jvp(lambda q: attend(q, k, v, s), (q,), (direction,))
            return (value, *gradients, tangent)
        return run

    def every(form):
        runs = {f"window={window} sinks={sinks}": derivatives(form, window, sinks)
                for window in (False, True) for sinks in (False, True)}
        return lambda *inputs: {case: run(*inputs) for case, run in runs.items()}

    assert_as_exact(every(native), every(gathered), draw,
                    f"paged decode width {width} softcap {softcap}", seeds=PAGED_DERIVATIVE_SEEDS,
                    truth_fn=every(wide))


def a_softcapped_model_decodes_a_paged_cache_on_par_with_its_compact_cache():
    """A bf16 decoder with a logit softcap decodes a paged cache on a GPU (where the step used to raise),
    its logits step by step on par with the compact cache's (check 1), the compact cache's reference
    decode in float64 the truth."""
    from decode_matrix import assert_paged_decode_on_par

    def model(layout, dtype):
        # Heads 16 wide, which the paged kernel's geometry takes.
        return CausalTransformer(**{**TINY_DECODER, "vocab_size": 64, "head_dim": 16, "dtype": dtype,
                                    "attn_logit_softcap": 20.0, "kv_cache": layout})

    assert_paged_decode_on_par(model, "softcapped paged decode", seeds=SOFTCAP_PAGED_SEEDS)


def greedy(layout: KVCache) -> np.ndarray:
    """What one decoder draws greedily after two prompts, 40 tokens each, through a cache of `layout`."""
    from dew.inference import TextGeneration
    from dew.sampling import Sampling

    model = CausalTransformer(vocab_size=13, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=128, dtype="float32")
    params = model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    prompts = np.array([[1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1]])
    task = TextGeneration(model.with_kv_cache(layout), params, sampling=Sampling(temperature=0))
    return np.asarray(task(prompts, 40, key=0).tokens)


def test_a_pool_draws_what_the_dense_cache_draws_and_one_too_small_for_every_row_is_refused():
    """A pool whole, or in two parts of a row each, draws what the dense cache draws; one that cannot give
    every row its pages, which nobody hands out outside a server, is refused before anything runs."""
    with pytest.raises(ValueError):
        greedy(KVCache(page_size=16, pages=10))
    dense = greedy(KVCache())
    for layout in (KVCache(page_size=16), KVCache(page_size=16, groups=2)):
        np.testing.assert_array_equal(greedy(layout), dense)


ROWS, CAPACITY, PAGE, KV_HEADS, WIDTH = 4, 96, 16, 2, 64
"""The stores below: their rows, a row's slots and a page's, and their key heads, 64 wide."""


class Store(nn.Module):
    """One attention module's store of `layout`: `keys` and `values` `[rows, slots, heads, width]` written,
    slot 5 by a serving step's own write (`write_tokens`), and read back to a reach of 32 and at `slots`; or,
    given a `query`, decoded by the paged `kernel`, the store's own choice where None."""

    layout: KVCache
    kernel: str | None = None

    @nn.compact
    def __call__(self, keys, values, slots=None, *, query=None, lengths=None, at=None):
        store = KVStore.open(self, KVSpec(self.layout, ROWS, CAPACITY, KV_HEADS, WIDTH, keys.dtype,
                                          value_dim=values.shape[-1]))
        if query is not None:
            kernel = self.kernel or store.paged_kernel(
                query, softcap=None, arithmetic=False, named="auto", sinks=None)
            assert kernel is not None
            return store.decode(query, lengths, kernel, None, at=at)
        store.write(keys.at[:, 5].set(0), values.at[:, 5].set(0),
                    jnp.broadcast_to(jnp.arange(CAPACITY), keys.shape[:2]))
        groups = self.layout.groups
        rows = GroupedRows(jnp.tile(jnp.arange(ROWS // groups), groups), groups=groups)
        store.write_tokens(keys[:, 5], values[:, 5], rows, jnp.full(ROWS, 5))
        with kv_cache.reaching(32):
            reached = store.read(cut=True)
        return reached, store.gather(slots)


def filled(layout: KVCache, keys, values, slots):
    """A store of `layout` holding `keys` and `values`, its pages drawn within each group, and what it reads
    back of them (`Store`)."""
    store = Store(layout)
    cache = store.init(jax.random.key(0), keys, values, slots)["cache"]
    if layout.page_size is not None:
        each = ROWS // layout.groups * CAPACITY // PAGE
        rng = np.random.default_rng(19335)
        cache = {**cache, "page_table": jnp.asarray(np.concatenate(
            [rng.permutation(each).reshape(-1, CAPACITY // PAGE) for _ in range(layout.groups)]), jnp.int32)}
    read, written = store.apply({"cache": cache}, keys, values, slots, mutable=["cache"])
    return read, written["cache"]


def stored(values, quantized: str | None):
    """`values` as a cache of `quantized` holds them."""
    if quantized is None:
        return values
    form = kv_formats.format_of(quantized)
    return form.decode(*form.encode(values), values.dtype)


@pytest.mark.parametrize("layout, dtype, value_width", [
    (KVCache(quantized="int8"), "float32", 48),
    (KVCache(quantized="float8_e4m3fn", page_size=PAGE), "float32", 64),
    (KVCache(quantized="mxfp8"), "bfloat16", 64),
    (KVCache(quantized="mxfp8", page_size=PAGE, groups=2), "float16", 64)],
    ids=["int8", "float8 paged", "mxfp8", "mxfp8 grouped"])
def test_a_store_reads_back_its_formats_rounding_of_what_was_written(layout, dtype, value_width):
    """Keys and values written to a quantized store by a call and by a serving step, read back to a reach
    and at slots of each row's own: the codes and scales of the format, to the bit, at the slots they were
    written at. An int8 store turns its keys alone, so its values may be of any width. The per-head formats
    round as NumPy does in IEEE arithmetic: the scale the largest magnitude over the code's, the code the
    nearest."""
    draws = np.random.default_rng(19379)
    keys, values = (jnp.asarray(draws.normal(size=(ROWS, CAPACITY, KV_HEADS, width)), dtype)
                    for width in (WIDTH, value_width))
    slots = jnp.asarray(np.sort(draws.permuted(np.tile(np.arange(CAPACITY), (ROWS, 1)), axis=1)[:, :3]))
    (reached, gathered), _ = filled(layout, keys, values, slots)
    basis = layout.key_rotation(WIDTH)
    turned = keys if basis is None else kv_formats.rotated(keys, basis)
    for whole, read, taken in zip((turned, values), reached, gathered, strict=True):
        held = np.asarray(stored(whole, layout.quantized))
        np.testing.assert_array_equal(read, held[:, :32])
        np.testing.assert_array_equal(taken, held[np.arange(ROWS)[:, None], slots])
    form = kv_formats.format_of(layout.quantized)
    if form.block_size is None:
        wide, most = np.asarray(values, np.float32), {"int8": 127, "float8_e4m3fn": 448}[layout.quantized]
        codes, scales = form.encode(values)
        scale = np.abs(wide).max(axis=-1) / np.float32(most)
        np.testing.assert_array_equal(scales, scale)
        near = wide * (np.float32(1) / scale)[..., None]
        np.testing.assert_array_equal(codes, (np.rint(near) if layout.quantized == "int8" else near).astype(
            form.code_dtype))


@INTERPRETS
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("target, kernel, quantized, groups, own, devices", [
    ("sm90", None, None, 2, False, 1), ("sm90", "rime", "float8_e4m3fn", 1, True, 1),
    ("sm103", None, "mxfp8", 1, False, 1), ("sm103", None, "mxfp8", 2, True, 1),
    ("sm90", "rime", None, 2, False, 2), ("sm90", "rime", "float8_e4m3fn", 2, True, 2)])
def test_a_paged_kernel_reads_a_pool_as_attention_reads_its_rows_gathered(target, kernel, quantized, groups,
                                                                          own, devices):
    """A decode over a pool whose pages are drawn, by Rime's paged decode, interpreted: on par with the
    reference over the same rows gathered (check 1). A query reads its row's
    first slots, or, two a row, slots of its own (a sparse layer's kept keys), one of them a lone slot's; a
    quantized pool's codes where they lie; a pool of two groups of rows through each group's own part. Over
    the two devices whose rows the groups are, each device reads its own group's pages and the compiled step
    gathers no pool (row 19335: every device was handed every group's pages at every layer of every step)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES

    layout = KVCache(page_size=PAGE, groups=groups, quantized=quantized)
    queries, kept = (2, 37) if own else (1, CAPACITY)
    rng = np.random.default_rng(19335)
    slots = np.tile(np.arange(CAPACITY, dtype=np.int32), (ROWS, queries, 1))
    if own:
        slots = np.sort(rng.permuted(slots, axis=-1)[..., :kept], axis=-1)
    lengths = rng.integers(2, kept + 1, ROWS * queries).astype(np.int32)
    lengths[:2] = kept, 1
    slots = np.where(np.arange(kept) < lengths.reshape(ROWS, queries, 1), slots, 0)
    mesh, texts = Mesh(np.array(jax.devices()[:devices]), ("data",)), []

    def drawn(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        return (*(jax.random.normal(stream, (ROWS, CAPACITY, KV_HEADS, WIDTH), jnp.bfloat16)
                  for stream in streams[:2]),
                jax.random.normal(streams[2], (ROWS * queries, 2 * KV_HEADS, WIDTH), jnp.bfloat16))

    fill = jax.jit(lambda keys, values: filled(layout, keys, values, jnp.zeros((ROWS, 1), jnp.int32))[1])

    @jax.jit
    def step(cache, keys, values, query, lengths, at):
        return Store(layout, kernel).apply({"cache": cache}, keys, values, query=query, lengths=lengths,
                                           at=at, mutable=["cache"])[0]

    @as_given
    def ours(keys, values, query):
        cache = fill(keys, values)
        by_row, by_page = (NamedSharding(mesh, PartitionSpec(*spec)) for spec in (("data",), (None, "data")))
        cache = {name: jax.device_put(leaf, by_row if name == "page_table" else by_page)
                 for name, leaf in cache.items()}
        given = cache, *jax.device_put((keys, values, query, lengths, slots if own else None), by_row)
        placed = contextlib.nullcontext() if devices == 1 else jax.set_mesh(mesh)
        assumed = contextlib.nullcontext() if target is None else generation.assumed(target)
        with nn.logical_axis_rules(DEFAULT_RULES), placed, assumed:
            if not texts:
                texts.append(step.lower(*given).compile().as_text())
            return np.asarray(step(*given))

    def reference(keys, values, query):
        read = (stored(held, quantized)[np.arange(ROWS)[:, None, None], slots].reshape(
            ROWS * queries, kept, KV_HEADS, WIDTH) for held in (keys, values))
        spans = attention_masks.spans(1, kept, ROWS * queries, lengths=jnp.asarray(lengths))
        return _over_spans(query[:, None], *read, spans)[:, 0]

    assert_as_exact(ours, jax.jit(reference), drawn, f"a pool decoded, {target}, {kernel}, {quantized}, "
                    f"{groups}, {own}, {devices}", seeds=8)
    gathers = [line for line in texts[0].splitlines() if "all-gather" in line]
    assert not gathers, gathers


@pytest.mark.parametrize("quantized", [None, "int8", "float8_e4m3fn"])
def test_a_pool_goes_to_rimes_decode_where_its_kernels_read_what_the_pool_holds(quantized):
    """Rime's decode for heads 8 wide reads 16-bit keys and no codes, where the one for heads 32 wide reads
    either: a quantized pool of narrow heads takes another kernel, whose route says so (it was given Rime's
    by its shape as if it held 16-bit keys, and XLA ran the launch's arithmetic in its place)."""
    def route(width: int) -> str:
        case = PagedCase(heads=8, kv_heads=2, head_dim=width, value_dim=width, dtype=jnp.dtype(jnp.bfloat16),
                         pool=KVCache(page_size=16, quantized=quantized).storage(jnp.dtype(jnp.bfloat16)),
                         page_size=16, quantized=quantized, groups=1, head_shards=1, softcap=None,
                         arithmetic=False, named="auto", rows=4, queries=1, keys=64, windowed=False,
                         sinks=False, query_sinks=False, biased=False)
        with generation.assumed("sm90"):
            return decided(PAGED, case).kernel

    assert route(32) == "rime" and (route(8) == "rime") == (quantized is None), (quantized, route(8))


@pytest.mark.parametrize("quantized, sinks, listed", [("int8", True, False), ("int8", False, True),
                                                      (None, True, True)])
def test_a_work_list_runs_where_rimes_plan_takes_it_with_the_layers_sinks(quantized, sinks, listed):
    """A mixed serving step's attention is one launch of Rime's decode where its plan takes that launch, the
    layer's attention sinks among what it is asked: over int8 pages it takes one without sinks and none with
    them, which ran as XLA's arithmetic in the launch's place, every row's pages read whole (row 20180). Its
    drawing rows then decode in a launch of a query each, which the plan takes, apart from its prompts."""
    rows, width = 4, 6
    model = CausalTransformer(vocab_size=50, attention_sinks=sinks, **{
        **TINY_DECODER, "num_layers": 1, "num_kv_heads": 2, "head_dim": 64, "max_seq_len": 128,
        "dtype": jnp.bfloat16}, kv_cache=KVCache(page_size=16, pages=rows * 8, quantized=quantized))
    params = jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    admitted = Admitted(slots=jnp.asarray([3, rows]), cursors=jnp.asarray([0, 0]), continuing=True,
                        tables=jnp.arange(16, dtype=jnp.int32).reshape(2, 8))

    def step(params):
        cache = model.apply(params, rows, method="init_cache", mutable=["cache"])[1]["cache"]
        valid = jnp.ones((1, rows + 2 * width), bool)
        return model.apply({**params, "cache": cache}, jnp.zeros(valid.shape, jnp.int32),
                           jnp.asarray([[0, 1]]), decode=True, mutable=["cache"], admitted=admitted,
                           coordinates=coordinates(valid.shape, valid=valid), method="states_and_logits_at")

    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(step)(params).jaxpr
    queries = {equation.invars[0].aval.shape[1] for equation in equations(traced)
               if equation.primitive.name == "composite"
               and equation.params["name"] == "rime.attention_decode_direct"}
    assert queries == {width if listed else 1}


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=2)
def test_a_tpu_decode_steps_paged_kernel_is_one_branch_of_a_conditional_on_a_mesh_splitting_rows():
    """A paged decode step's choice between the TPU's paged kernel, for rows each holding one document, and
    the gathered rows a row's own document narrows stays a conditional, which runs one branch, under the
    layers' scanned stack and on a v6e mesh splitting the rows, where a select would run both."""
    from sharded import placed, tpu_mesh

    mesh = tpu_mesh(data=2)
    # Heads 128 wide, the kernel's lanes.
    decoder = CausalTransformer(vocab_size=29, emb_features=32, num_layers=2, num_heads=4, num_kv_heads=2,
                                head_dim=128, mlp_features=64, max_seq_len=64, dtype="bfloat16",
                                kv_cache=KVCache(page_size=16))
    tokens = jax.ShapeDtypeStruct((2, 1), jnp.int32)
    params = jax.eval_shape(decoder.init, jax.random.key(0), tokens)
    cache = jax.eval_shape(lambda params: allocated_cache(decoder, params, 2), params)

    def step(params, cache, tokens):
        return decoder.apply({**params, "cache": cache}, tokens, decode=True, mutable=["cache"])

    with generation.assumed("v6e"), jax.set_mesh(mesh), jax.default_matmul_precision("default"):
        traced = jax.jit(step).trace(placed(params, mesh), placed(cache, mesh), placed(tokens, mesh, "data"))

    def conditional(equation) -> bool:
        return equation.primitive.name == "cond"

    def launches(graph, **within) -> bool:
        return any(equation.primitive.name == "pallas_call"
                   for equation in equations(graph, platform="tpu", **within))

    holding = [[launches(branch) for branch in equation.params["branches"]]
               for equation in equations(traced.jaxpr, platform="tpu")
               if conditional(equation) and launches(equation.params)]
    assert holding and all(sum(branches) == 1 for branches in holding), holding
    assert not launches(traced.jaxpr, prune=conditional)


def test_a_block_scaled_tile_decodes_the_formats_edge_scales_as_the_format_does():
    """An MXFP8 tile (`formats.decode_mx_tile`, a scale of a power of two a block of 32, as a grouped
    product's loads decode it) holds the format's edge scales, 2^-127 and the NaN of 0xFF, as the format's own
    decode does; and a width no block divides is refused (row 19379)."""
    from dew.nn.kernels import formats

    with pytest.raises(ValueError):
        kv_formats.format_of("mxfp8").validate_width(48)
    codes, edges = jnp.ones((2, 64), jnp.float8_e4m3fn), jnp.asarray([[0x00, 0x7F], [0xFF, 0x80]], jnp.uint8)
    np.testing.assert_array_equal(
        formats.decode_mx_tile(codes, edges, jnp.float32),
        formats.MxFp8(codes, jax.lax.bitcast_convert_type(edges, jnp.float8_e8m0fnu)).decoded(jnp.float32))


def test_an_unnamed_cached_calls_documents_read_each_query_its_own_documents_keys_in_order():
    """A multi-token cached call naming no documents continues its row's last (row 17325): over a row whose
    cache holds three documents (slots 0-2, 3-5, 6-9, the call's own keys at 8 and 9, two slots unfilled),
    its documents (`cached_documents`) are ascending ids with its padding last, as a packed sequences'
    kernel reads them (the call's from 2, the earlier ones' all 1), so each of its queries sees its own
    document's keys up to its own slot and none of the earlier documents' (`cross_document_mask`), where its
    earlier documents' keys read as padding ahead of its own."""
    kept = jnp.asarray([[1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 0, 0]])
    held, slots = jnp.arange(12)[None] < 10, jnp.asarray([[8, 9]])
    seen = cross_document_mask(cached_documents(slots, kept, held), causal=True, sliding_window=None)[:, 0]
    expected = (kept[:, None, :] == 3) & (jnp.arange(12)[None, None, :] <= slots[:, :, None])
    np.testing.assert_array_equal(seen, expected)
