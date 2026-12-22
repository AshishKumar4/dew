"""The decode cache's storage keeps what attention reads from it.

A quantized store keeps the logits of a checkpoint whose keys carry outlier
channels, within its format's rounding; a paged pool is read by the Pallas
kernel as the gather reads it; and a pool nobody hands out refuses to alias
rows.
"""


import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_store import ShapedAlike
from flax import linen as nn
from generation_support import COMPILES_ON_CPU, INTERPRETS
from model_support import TINY_DECODER
from reference_error import as_given, assert_as_exact

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import generation
from dew.nn.kv_cache import KVCache, KVSpec, KVStore, _gathered_attention, gpu_paged
from dew.nn.paged_entries import gather_pages


class Holder(nn.Module):
    """One attention module's cache: write keys and values, then read them back."""

    layout: KVCache
    dtype: jnp.dtype = jnp.float32
    keys_as_values: bool = False

    @nn.compact
    def __call__(self, key, value):
        rows, tokens, heads, width = key.shape
        store = KVStore.open(self, KVSpec(self.layout, rows, tokens, heads, width, self.dtype,
                                          keys_as_values=self.keys_as_values))
        if self.has_variable("cache", "written"):
            store.write(key, value, jnp.broadcast_to(jnp.arange(tokens), (rows, tokens)))
        self.variable("cache", "written", lambda: True)
        return store.read()


def stored(layout, keys, values=None, dtype=jnp.float32):
    """What a store written with `keys` (and `values`) reads back."""
    values = keys if values is None else values
    holder = Holder(layout, dtype)
    cache = holder.init(jax.random.key(0), keys, values)["cache"]
    return holder.apply({"cache": cache}, keys, values, mutable=["cache"])[0]


def logits(queries, keys):
    return jnp.einsum("bqhd,bkhd->bhqk", queries, keys)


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
        return gpu_paged(softcap)(*args)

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


def greedy(layout):
    """The tokens a one-layer decoder draws greedily for two prompts and 40 new tokens through a cache of
    `layout`, from the same weights whatever the layout."""
    from dew.inference import TextGeneration
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.sampling import Sampling

    def model(cache):
        return CausalTransformer(vocab_size=13, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                                 mlp_features=32, max_seq_len=128, dtype="float32", kv_cache=cache)

    params = model(KVCache()).init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    prompts = np.array([[1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1]])
    return TextGeneration(model(layout), params, sampling=Sampling(temperature=0))(prompts, 40, key=0).tokens


def test_a_pool_draws_what_the_dense_cache_draws_and_one_too_small_for_every_row_is_refused():
    """Outside a server nobody hands out pages, so a pool that cannot give every row its default block is
    refused before anything runs, rather than dropping the writes of the rows past it. A pool whole, or in
    two parts, one per row (each row's table counting pages from the start of its own part, every read and
    write mapped over the parts), draws what the dense cache draws."""
    with pytest.raises(ValueError):
        greedy(KVCache(page_size=16, pages=10))
    dense = greedy(KVCache())
    for layout in (KVCache(page_size=16), KVCache(page_size=16, groups=2)):
        np.testing.assert_array_equal(greedy(layout), dense)


class Decoder(nn.Module):
    """One attention module's paged store of `capacity` slots a row: its keys and values written at their
    slots, then one query a row decoded over the first `lengths` slots of that row (`KVStore.decode`), through
    the paged kernel the store's selection gives the step (`KVStore.paged_kernel`)."""

    layout: KVCache
    capacity: int

    @nn.compact
    def __call__(self, key, value, positions, query, lengths):
        rows, _, heads, width = key.shape
        store = KVStore.open(self, KVSpec(self.layout, rows, self.capacity, heads, width, key.dtype))
        if not self.has_variable("cache", "written"):
            self.variable("cache", "written", lambda: True)
            return None
        store.write(key, value, positions)
        kernel = store.paged_kernel(query, softcap=None, arithmetic=False, named="auto")
        return store.decode(query, lengths, kernel, None)



def _decode_drawn(rows: int, capacity: int, kv_heads: int, width: int):
    """A decode step's draws by seed: a cache's keys and values `[rows, capacity, kv_heads, width]` and a
    query a row of twice the key heads, unit Gaussians in bf16."""
    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        key, value = (jax.random.normal(stream, (rows, capacity, kv_heads, width), jnp.bfloat16)
                      for stream in streams[:2])
        return key, value, jax.random.normal(streams[2], (rows, 2 * kv_heads, width), jnp.bfloat16)

    return draw



@INTERPRETS
def test_a_grouped_pools_decode_reads_each_group_s_pages_through_the_template_interpreted():
    """A bf16 pool split between two groups of rows (`KVCache.groups`), which the GPU's Pallas paged kernel
    turns down, decoded on an H100 by the attention template's decode over the pages (`PAGED`'s template
    kernel), each row through its own group's part of the pool (`KVStore._absolute`): on par with the
    reference path over the rows written dense (check 1)."""
    from dew.nn.kernels.templates import attention as template

    rows, capacity, kv_heads, width = 4, 128, 2, 64
    lengths = jnp.asarray([128, 70, 9, 101], jnp.int32)
    decoder = Decoder(KVCache(page_size=64, groups=2), capacity)
    positions = jnp.broadcast_to(jnp.arange(capacity), (rows, capacity))

    def ours(key, value, query):
        with generation.assumed("sm90"):
            cache = decoder.init(jax.random.key(0), key, value, positions, query, lengths)["cache"]
            return decoder.apply({"cache": cache}, key, value, positions, query, lengths,
                                 mutable=["cache"])[0]

    def reference(key, value, query):
        spans = template.spans(1, capacity, rows, lengths=lengths)
        return template.reference(query[:, None], key, value, spans)[:, 0]

    assert_as_exact(jax.jit(ours), jax.jit(reference), _decode_drawn(rows, capacity, kv_heads, width),
                    "grouped pool's template decode", seeds=8)



class Keeper(nn.Module):
    """One attention module's paged store of 96 slots a row, two queries a row each decoded over slots of its
    own (`KVStore.decode`'s `at`), or one over its row's first where `at` is None, through the paged
    `kernel`."""

    layout: KVCache
    kernel: str

    @nn.compact
    def __call__(self, query, at, lengths):
        rows, width = (query if at is None else at).shape[0], query.shape[-1]
        store = KVStore.open(self, KVSpec(self.layout, rows, 96, 2, width, query.dtype))
        return store.decode(query, lengths, self.kernel, None, at=at)


@INTERPRETS
@pytest.mark.parametrize("kernel, quantized", [("template", None), ("template", "float8_e4m3fn"),
                                               ("triton", None)])
def test_a_query_of_its_own_slots_reads_them_where_the_pool_keeps_them(kernel, quantized):
    """Two queries a row, each over slots of its own (a sparse layer's kept keys): scattered over its row's
    pages, whose places in the pool are drawn, as many as each keeps (one a lone slot's), the rest of its
    slots 0's. The attention template's decode and Dew's Pallas kernel, interpreted, read them from the pool
    of 16-slot pages itself, a float8 one's codes too: on par with the reference over the slots read out one
    by one (check 1)."""
    from dew.nn.kernels.templates import attention as template

    rows, queries, capacity, page, kv_heads, width, kept = 3, 2, 96, 16, 2, 64, 37
    rng = np.random.default_rng(19335)
    table = rng.permutation(rows * capacity // page).reshape(rows, -1).astype(np.int32)
    counts = np.array([[37, 1], [12, 30], [36, 5]], np.int32)
    at = np.zeros((rows, queries, kept), np.int32)
    for row, query in np.ndindex(rows, queries):
        at[row, query, :counts[row, query]] = np.sort(rng.permutation(capacity)[:counts[row, query]])
    pages = table[np.arange(rows)[:, None, None], at // page].reshape(rows * queries, kept)
    places, lengths = (at % page).reshape(rows * queries, kept), jnp.asarray(counts.reshape(-1))
    layout = KVCache(page_size=page, quantized=quantized)
    keeper = Keeper(layout, kernel)

    def drawn(seed: int):
        streams = jax.random.split(jax.random.key(seed), 5)
        pool = (kv_heads, table.size, page)
        query = jax.random.normal(streams[0], (rows * queries, 2 * kv_heads, width), jnp.bfloat16)
        key, value = (jax.random.normal(stream, (*pool, width), jnp.bfloat16).astype(
            layout.storage(jnp.bfloat16)) for stream in streams[1:3])
        scales = () if quantized is None else tuple(
            jax.random.uniform(stream, pool, jnp.float32, 0.5, 2.0) for stream in streams[3:])
        return query, key, value, *scales

    def ours(query, key, value, *scales):
        cache = {"cached_key": key, "cached_value": value, "page_table": jnp.asarray(table),
                 **dict(zip(("key_scale", "value_scale"), scales, strict=False))}
        with generation.assumed("sm90") if kernel == "template" else contextlib.nullcontext():
            return keeper.apply({"cache": cache}, query, jnp.asarray(at), lengths, mutable=["cache"])[0]

    def reference(query, key, value, *scales):
        if scales:
            key, value = (codes.astype(scale.dtype) * scale[..., None]
                          for codes, scale in zip((key, value), scales, strict=True))
        key, value = (jnp.moveaxis(held[:, pages, places], 0, 2).astype(query.dtype) for held in (key, value))
        spans = template.spans(1, kept, rows * queries, lengths=lengths)
        return template.reference(query[:, None], key, value, spans)[:, 0]

    assert_as_exact(jax.jit(ours), jax.jit(reference), drawn, f"kept slots over pages, {kernel}, {quantized}",
                    seeds=8)


@INTERPRETS
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("own", [False, True], ids=["row-slots", "own-slots"])
@pytest.mark.parametrize("quantized", [None, "float8_e4m3fn"])
def test_a_grouped_pools_decode_on_a_mesh_hands_each_device_its_own_groups_pages(quantized, own):
    """A pool of two groups of rows over the two devices whose rows they are, decoded by the attention
    template, each query over its row's first slots or over slots of its own (a sparse layer's kept keys):
    each device reads its own group's pages through its rows' own tables, the compiled step gathering no pool
    (row 19335's review: the tables indexed the pool whole, so each device was handed every group's pages at
    every layer of every step), on par with the reference over the slots read out one by one (check 1)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.templates import attention as template

    rows, groups, capacity, page, kv_heads, width, kept = 4, 2, 96, 16, 2, 64, 37
    rng = np.random.default_rng(19335)
    each = rows // groups * capacity // page
    table = np.concatenate([rng.permutation(each).reshape(rows // groups, -1) for _ in range(groups)]
                           ).astype(np.int32)
    queries = 2 if own else 1
    slots = np.tile(np.arange(capacity, dtype=np.int32), (rows, queries, 1))
    if own:
        slots = np.sort(rng.permuted(slots, axis=-1)[..., :kept], axis=-1)
    lengths = rng.integers(1, slots.shape[-1] + 1, rows * queries).astype(np.int32)
    whole = table + (np.arange(rows, dtype=np.int32) // (rows // groups) * each)[:, None]
    pages = whole[np.arange(rows)[:, None, None], slots // page].reshape(rows * queries, -1)
    places = (slots % page).reshape(rows * queries, -1)
    layout = KVCache(page_size=page, groups=groups, quantized=quantized)
    keeper, mesh = Keeper(layout, "template"), Mesh(np.array(jax.devices()[:2]), ("data",))
    texts = []

    def drawn(seed: int):
        streams = jax.random.split(jax.random.key(seed), 5)
        pool = (kv_heads, groups * each, page)
        query = jax.random.normal(streams[0], (rows * queries, 2 * kv_heads, width), jnp.bfloat16)
        key, value = (jax.random.normal(stream, (*pool, width), jnp.bfloat16).astype(
            layout.storage(jnp.bfloat16)) for stream in streams[1:3])
        scales = () if quantized is None else tuple(
            jax.random.uniform(stream, pool, jnp.float32, 0.5, 2.0) for stream in streams[3:])
        return query, key, value, *scales

    @jax.jit
    def step(cache, query, at, lengths):
        return keeper.apply({"cache": cache}, query, at, lengths, mutable=["cache"])[0]

    @as_given
    def ours(query, key, value, *scales):
        by_row, by_page = (NamedSharding(mesh, PartitionSpec(*spec)) for spec in (("data",), (None, "data")))
        cache = {name: jax.device_put(leaf, by_page) for name, leaf in zip(
            ("cached_key", "cached_value", "key_scale", "value_scale"), (key, value, *scales), strict=False)}
        given = ({**cache, "page_table": jax.device_put(table, by_row)},
                 *jax.device_put((query, slots if own else None, lengths), by_row))
        with nn.logical_axis_rules(DEFAULT_RULES), jax.set_mesh(mesh), generation.assumed("sm90"):
            if not texts:
                texts.append(step.lower(*given).compile().as_text())
            return np.asarray(step(*given))

    def reference(query, key, value, *scales):
        if scales:
            key, value = (codes.astype(scale.dtype) * scale[..., None]
                          for codes, scale in zip((key, value), scales, strict=True))
        key, value = (jnp.moveaxis(held[:, pages, places], 0, 2).astype(query.dtype) for held in (key, value))
        spans = template.spans(1, slots.shape[-1], rows * queries, lengths=jnp.asarray(lengths))
        return template.reference(query[:, None], key, value, spans)[:, 0]

    assert_as_exact(ours, jax.jit(reference), drawn, f"a grouped pool on a mesh, {quantized}, {own}", seeds=8)
    gathers = [line for line in texts[0].splitlines() if "all-gather" in line]
    assert not gathers, gathers


def _paged_decoder() -> CausalTransformer:
    """A bf16 decoder of two layers whose cache is paged 16 slots a page, its heads 128 wide (the TPU paged
    kernel's lanes)."""
    return CausalTransformer(vocab_size=29, emb_features=32, num_layers=2, num_heads=4, num_kv_heads=2,
                             head_dim=128, mlp_features=64, max_seq_len=64, dtype="bfloat16",
                             kv_cache=KVCache(page_size=16))


def _kernel_branches(text: str, kind: str) -> tuple[list[tuple[bool, ...]], bool]:
    """For each conditional of the lowered module `text` (`stablehlo.case`, in a called function too),
    whether each of its branches launches a kernel of `kind` (`instrumentation.custom_call_kind`); and
    whether one launches outside every conditional."""
    from jax._src.interpreters import mlir
    from jax.extend.mlir import ir

    from dew.telemetry.instrumentation import custom_call_kind

    found: list[tuple[bool, ...]] = []
    outside: list[bool] = []
    with mlir.make_ir_context():
        module = ir.Module.parse(text)
        functions = {ir.StringAttr(op.attributes["sym_name"]).value: op.operation
                     for op in module.body.operations if op.operation.name == "func.func"}

        def called(operation):
            return functions[ir.FlatSymbolRefAttr(operation.attributes["callee"]).value]

        def held(region) -> list:
            return [operation.operation for block in region.blocks for operation in block.operations]

        def kernel(operation) -> bool:
            if operation.name != "stablehlo.custom_call":
                return False
            return custom_call_kind(ir.StringAttr(operation.attributes["call_target_name"]).value) == kind

        def nested(operation) -> list:
            # The operations an operation holds: its regions', or a called function's body.
            if operation.name == "func.call":
                return held(called(operation).regions[0])
            return [each for region in operation.regions for each in held(region)]

        def launches(operations) -> bool:
            return any(kernel(operation) or launches(nested(operation)) for operation in operations)

        def walk(operations, *, conditional: bool) -> None:
            for operation in operations:
                if operation.name == "stablehlo.case":
                    found.append(tuple(launches(held(region)) for region in operation.regions))
                if kernel(operation) and not conditional:
                    outside.append(True)
                walk(nested(operation), conditional=conditional or operation.name == "stablehlo.case")

        walk(held(functions["main"].regions[0]), conditional=False)
    return found, bool(outside)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=2)
def test_a_tpu_decode_steps_paged_kernel_is_one_branch_of_a_conditional_on_a_mesh_splitting_rows():
    """A paged decode step's choice between the TPU's paged kernel, for rows each holding one document, and
    the gathered rows a row's own document narrows (`CausalSelfAttention._plain_step`) stays a conditional,
    which runs one branch, under the layers' scanned stack and on a v6e mesh splitting the rows (a select
    under a vectorizing map would run both): lowered for that mesh, each Mosaic TPU kernel lies in one branch
    of a conditional, and none outside one."""
    from sharded import placed, tpu_lowering, tpu_mesh

    mesh = tpu_mesh(data=2)
    decoder = _paged_decoder().clone()
    tokens = jax.ShapeDtypeStruct((2, 1), jnp.int32)
    params = jax.eval_shape(decoder.init, jax.random.key(0), tokens)
    cache = jax.eval_shape(lambda params: decoder.apply(params, 2, method=CausalTransformer.init_cache,
                                                        mutable=["cache"])[1]["cache"], params)

    def step(params, cache, tokens):
        return decoder.apply({**params, "cache": cache}, tokens, decode=True, mutable=["cache"])

    with jax.default_matmul_precision("default"):
        text = tpu_lowering(step, (placed(params, mesh), placed(cache, mesh), placed(tokens, mesh, "data")),
                            mesh)
    found, outside = _kernel_branches(text, "mosaic_tpu")
    holding = [branches for branches in found if any(branches)]
    assert holding and all(sum(branches) == 1 for branches in holding) and not outside, (found, outside)


PAGED_DERIVATIVE_SEEDS = 8
"""The native paged kernel's declared seeds, each width, window, softcap and sinks alike: sized 8 on an A100
and on an H100 by paired `seeds_for` (receipts ig-size1931@a100 and @h100 at 0ba9b5312; the test runs only
on a GPU)."""

SOFTCAP_PAGED_SEEDS = 8
"""The softcapped paged decode's declared draws (check 1)."""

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


@COMPILES_ON_CPU
def test_mxfp8_kv_format_and_paged_decode_kernel_match_decoded_reference_with_zero_spills():
    """Row 19379: typed `kv_formats.KVFormat` (`mxfp8` block-32 E8M0) round-trips code/scale shapes and
    canonical E8M0 edge bytes (`0x00` exponent `-127` and `0xFF` OCP NaN), allows `int8` unequal value width
    without allocating Hadamard matrices in `KVSpec.leaves`, routes both `bf16` and `fp16` (and grouped
    `groups=2`) `mxfp8` pools to Triton `attend_paged` matching decoded float32 attention (multi-slot and
    `page_size=1`), and compiles on `sm103` with `ptxas` zero spills and zero frame."""
    from kernel_compile import lowered_for
    from reference_error import assert_rows_near

    from dew.nn import kv_cache, kv_formats
    from dew.nn.kernels import decode_attention, formats
    from dew.nn.kernels.templates import assembled, product

    rng = np.random.default_rng(19379)
    fmt = kv_formats.format_of("mxfp8")
    assert fmt.code_dtype == jnp.dtype(jnp.float8_e4m3fn)
    assert fmt.scale_dtype == jnp.dtype(product.MXFP8.scale) and fmt.block_size == product.MXFP8.depth
    assert fmt.scale_shape((2, 8, 16, 128), paged=True) == (2, 8, 16, 4)
    assert fmt.scale_shape((2, 64, 2, 128), paged=False) == (2, 2, 64, 4)
    with pytest.raises(ValueError):
        fmt.validate_width(48)
    # INT8 rotates keys alone: unequal value width (128/96) and keys_as_values=True validate cleanly in
    # shape-only `KVSpec.leaves()` without constructing a Hadamard matrix. Intercept `kv_cache.hadamard`
    # directly (what `KVCache.key_rotation` calls) and verify that `key_rotation` itself trips the guard.
    orig_hadamards = (kv_cache.hadamard, kv_formats.hadamard)

    def _no_hadamard(_size: int) -> jax.Array:
        raise AssertionError("KVSpec.leaves() must not allocate a Hadamard matrix")

    kv_cache.hadamard = kv_formats.hadamard = _no_hadamard
    try:
        with pytest.raises(AssertionError):
            KVCache(quantized="int8", page_size=16).key_rotation(128)
        unequal_leaves = KVSpec(KVCache(quantized="int8", page_size=16), 2, 32, 2, 128, jnp.bfloat16,
                                value_dim=96).leaves()
        assert unequal_leaves["cached_value"].shape[-1] == 96
        shared_int8 = KVSpec(KVCache(quantized="int8", page_size=16), 2, 32, 2, 128, jnp.bfloat16,
                             keys_as_values=True).leaves()
        assert "cached_key" in shared_int8 and "cached_value" in shared_int8
    finally:
        kv_cache.hadamard, kv_formats.hadamard = orig_hadamards
    # Canonical E8M0 decode edge bytes: 0x00 (exponent -127) and 0xFF (OCP NaN scale).
    edge_codes = jnp.ones((2, 64), jnp.float8_e4m3fn)
    edge_u8 = jnp.asarray([[0x00, 0x7F], [0xFF, 0x80]], jnp.uint8)
    edge_scales = jax.lax.bitcast_convert_type(edge_u8, jnp.float8_e8m0fnu)
    got_edge = np.asarray(kv_formats.decode_mx_tile(edge_codes, edge_u8, jnp.float32))
    ref_edge = np.asarray(formats.MxFp8(edge_codes, edge_scales).decoded(jnp.float32))
    np.testing.assert_array_equal(np.isnan(got_edge), np.isnan(ref_edge))
    np.testing.assert_array_equal(got_edge[~np.isnan(ref_edge)], ref_edge[~np.isnan(ref_edge)])

    rows, heads, kv_heads, width = 2, 4, 2, 128
    q = jnp.asarray(rng.normal(size=(rows, heads, width)) * 0.25, jnp.bfloat16)
    for page_size, pages_per_row, lengths_np in ((16, 4, [27, 52]), (1, 32, [19, 31])):
        total_pages = rows * pages_per_row + 4
        k_raw = jnp.asarray(rng.normal(size=(kv_heads, total_pages, page_size, width)) * 0.5, jnp.bfloat16)
        v_raw = jnp.asarray(rng.normal(size=(kv_heads, total_pages, page_size, width)) * 0.5, jnp.bfloat16)
        k_codes, k_scales = fmt.encode(k_raw)
        v_codes, v_scales = fmt.encode(v_raw)
        k_dec = fmt.decode(k_codes, k_scales, jnp.bfloat16)
        v_dec = fmt.decode(v_codes, v_scales, jnp.bfloat16)
        table = jnp.asarray(rng.permutation(total_pages)[:rows * pages_per_row].reshape(rows, pages_per_row),
                            jnp.int32)
        lengths = jnp.asarray(lengths_np, jnp.int32)
        got = decode_attention.attend_paged(
            q, k_codes, v_codes, table, lengths, scales=kv_formats.ScalePair(k_scales, v_scales),
            interpret=True)
        ref = decode_attention.attend_paged(q, k_dec, v_dec, table, lengths, interpret=True)
        assert_rows_near(got.reshape(-1, width), ref.reshape(-1, width),
                         f"mxfp8 paged decode page={page_size}", scaled=2e-2)

    s_q = jax.ShapeDtypeStruct((2, 8, 128), jnp.bfloat16)
    s_kv = jax.ShapeDtypeStruct((2, 16, 16, 128), jnp.float8_e4m3fn)
    s_sc = jax.ShapeDtypeStruct((2, 16, 16, 4), jnp.float8_e8m0fnu)
    s_tab = jax.ShapeDtypeStruct((2, 8), jnp.int32)
    s_len = jax.ShapeDtypeStruct((2,), jnp.int32)

    def compiled_paged(q_in, kc, vc, tab, ln, ks, vs):
        return decode_attention.attend_paged(
            q_in, kc, vc, tab, ln, scales=kv_formats.ScalePair(ks, vs))

    compiled = lowered_for(compiled_paged, (s_q, s_kv, s_kv, s_tab, s_len, s_sc, s_sc), "sm103").compile()
    bins = [b for b in assembled.binaries(compiled) if b.kernel.startswith("paged_decode_attention")]
    assert bins and not any(b.spills or b.frame for b in bins), [
        (b.kernel, b.registers, b.spills, b.frame) for b in bins]

    _check_mxfp8_kvstore_end_to_end(rng, rows, heads, kv_heads, width)


def _check_mxfp8_kvstore_end_to_end(rng, rows: int, heads: int, kv_heads: int, width: int) -> None:
    """Verify `KVStore` with `KVCache(quantized='mxfp8')` in dense, paged (`bf16` and `fp16`), and grouped
    (`groups=2`) layouts: write, mixed `write_tokens`, reach-bounded `read`, sparse `gather`, and
    `KVStore.decode` routing to `'triton'`."""
    from reference_error import assert_rows_near

    from dew.nn import kv_cache, kv_formats
    from dew.nn.kernels import generation
    from dew.nn.paged_entries import GroupedRows

    cap = 64
    pos = jnp.broadcast_to(jnp.arange(cap, dtype=jnp.int32), (rows, cap))
    lengths = jnp.asarray([27, 52], jnp.int32)
    fmt = kv_formats.format_of("mxfp8")

    class Probe(nn.Module):
        layout: KVCache

        @nn.compact
        def __call__(self, key, value, positions, query, lens):
            store = KVStore.open(self, KVSpec(self.layout, rows, cap, kv_heads, width, key.dtype))
            if not self.has_variable("cache", "init"):
                self.variable("cache", "init", lambda: True)
                return None
            store.write(key, value, positions)
            tok_rows = GroupedRows(
                jnp.tile(jnp.arange(rows // self.layout.groups, dtype=jnp.int32), self.layout.groups),
                groups=self.layout.groups)
            store.write_tokens(key[:, 0], value[:, 0], tok_rows, jnp.asarray([0, 0], jnp.int32))
            with kv_cache.reaching(32):
                rk, rv = store.read(cut=True)
            gk, gv = store.gather(jnp.asarray([[0, 5, 19], [1, 17, 51]], jnp.int32))
            if self.layout.page_size is not None:
                with generation.assumed("sm103"):
                    kernel = store.paged_kernel(query, softcap=None, arithmetic=False, named="auto")
                    assert kernel == "triton", kernel
                    out = store.decode(query, lens, kernel, None)
            else:
                out = None
            return rk, rv, gk, gv, out

    for layout, run_dt in (
        (KVCache(quantized="mxfp8"), jnp.bfloat16),
        (KVCache(quantized="mxfp8", page_size=16), jnp.bfloat16),
        (KVCache(quantized="mxfp8", page_size=16), jnp.float16),
        (KVCache(quantized="mxfp8", page_size=16, groups=2), jnp.bfloat16),
    ):
        k_in = jnp.asarray(rng.normal(size=(rows, cap, kv_heads, width)) * 0.5, run_dt)
        v_in = jnp.asarray(rng.normal(size=(rows, cap, kv_heads, width)) * 0.5, run_dt)
        q_in = jnp.asarray(rng.normal(size=(rows, heads, width)) * 0.25, run_dt)
        k_ref = fmt.decode(*fmt.encode(k_in), run_dt)
        v_ref = fmt.decode(*fmt.encode(v_in), run_dt)
        probe = Probe(layout)
        cache = probe.init(jax.random.key(0), k_in, v_in, pos, q_in, lengths)["cache"]
        key_scale = cache["key_scale"]
        assert isinstance(key_scale, jax.Array) and key_scale.dtype == jnp.dtype(jnp.float8_e8m0fnu)
        rk, rv, gk, gv, out = probe.apply({"cache": cache}, k_in, v_in, pos, q_in, lengths,
                                          mutable=["cache"])[0]
        assert rk.shape == (rows, 32, kv_heads, width)
        np.testing.assert_array_equal(np.asarray(rk), np.asarray(k_ref[:, :32]))
        np.testing.assert_array_equal(np.asarray(rv), np.asarray(v_ref[:, :32]))
        np.testing.assert_array_equal(np.asarray(gk[0]), np.asarray(k_ref[0, [0, 5, 19]]))
        np.testing.assert_array_equal(np.asarray(gv[1]), np.asarray(v_ref[1, [1, 17, 51]]))
        if out is not None:
            from dew.nn.kernels.templates import attention as template

            ref_out = template.reference(
                q_in[:, None], k_ref, v_ref, template.spans(1, cap, rows, lengths=lengths))[:, 0]
            assert_rows_near(out.reshape(-1, width), ref_out.reshape(-1, width),
                             "kvstore mxfp8 paged decode", scaled=2e-2)



