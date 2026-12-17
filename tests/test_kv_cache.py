"""The decode cache's storage keeps what attention reads from it.

A quantized store keeps the logits of a checkpoint whose keys carry outlier
channels, within its format's rounding; a paged pool is read by the Pallas
kernel as the gather reads it; and a pool nobody hands out refuses to alias
rows.
"""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from generation_support import INTERPRETS
from model_support import TINY_DECODER
from reference_error import assert_as_exact

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import generation
from dew.nn.kv_cache import KVCache, KVSpec, KVStore, _gather_pages, _gathered_attention, gpu_paged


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
            q[:, None], _gather_pages(k, table, 1), _gather_pages(v, table, 1),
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


def test_a_retention_restores_each_exited_rows_written_slots_where_its_table_places_them():
    """A retention of each row's last pass over a pool of pages (`kv_retention.kept_rows`, a stopping or
    counted loop's over a cache its passes share): the slots a call's tokens of an exited row took, after its
    cursor as the call found it, read back from the held pool through the pages its table names, a token
    crossing into its next page among them; every other slot, a row still running's and the pool's rest, as
    the latest pass left it (row 17480's review: an exit's witness left the pooled retention unread)."""
    from dew.nn.kv_cache import CURSOR, TABLE
    from dew.nn.kv_retention import CallTokens, kept_rows

    heads, pages, size, dim = 2, 4, 4, 3
    held_pool = jnp.arange(heads * pages * size * dim, dtype=jnp.float32).reshape(heads, pages, size, dim) + 1
    latest_pool = -held_pool
    table = jnp.asarray([[2, 0], [1, 3]], jnp.int32)
    entering = jnp.asarray([3, 1], jnp.int32)

    def store(pool, cursor):
        return {"layers_0": {"attention": {"cached_key": pool, TABLE: table, CURSOR: cursor}}}

    kept = kept_rows(store(held_pool, entering + 2), store(latest_pool, entering + 2),
                     jnp.asarray([True, False]), store(held_pool, entering), CallTokens((2, 2)))
    pool = np.asarray(kept["layers_0"]["attention"]["cached_key"])
    expected = np.asarray(latest_pool).copy()
    # Row 0's two tokens at slots 3 and 4: its first page's last slot and its second page's first.
    for page, offset in ((2, 3), (0, 0)):
        expected[:, page, offset] = np.asarray(held_pool)[:, page, offset]
    np.testing.assert_array_equal(pool, expected)


@pytest.mark.parametrize("offloaded", [False, True], ids=["device", "offloaded"])
def test_a_retention_restores_a_slot_leafs_entries_its_exited_rows_tokens_wrote(offloaded):
    """A retention (`kv_retention.kept_rows`) of a paged store's slot leaves, as the cache's holders state
    them (`Opened.per`): a QSA indexer's raw keys, an entry a slot (`INDEX_KEYS`), and its compressed windows,
    an entry a run of four slots (`INDEX_WINDOWS`, `SlotLeaf(per=4)`), in pages of eight slots. An exited
    row's tokens at slots 6, 7 and 8 have its raw keys at those three slots and its one window they closed,
    slot 7's, at its page's second entry (`kv_cache.paged_places`), as the held pass left them, on the device
    or offloaded; every other entry, a running row's window its token closed and the rest of the exited
    row's pages among them, as the latest pass left it (row 17480's review: a window's entry was restored at a
    slot's place, then a slot leaf's whole pages for a token's entry)."""
    from dew.nn.kv_cache import CURSOR, INDEX_KEYS, INDEX_WINDOWS, TABLE, Opened
    from dew.nn.kv_retention import CallTokens, kept_rows

    pages, size, per, width = 4, 8, 4, 3
    keys = jnp.zeros((1, pages, size, 2), jnp.float32)
    shapes = {INDEX_KEYS: (1, pages, size, width), INDEX_WINDOWS: (1, pages, size // per, width)}
    held = {name: jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) + 1
            for name, shape in shapes.items()}
    latest = {name: -leaf for name, leaf in held.items()}
    if offloaded:
        held, latest = (jax.device_put(each, jax.memory.Space.Host) for each in (held, latest))
    table = jnp.asarray([[2, 0], [1, 3]], jnp.int32)
    entering = jnp.asarray([6, 2], jnp.int32)

    def store(leaves, cursor):
        return {"layers_0": {"attention": {"cached_key": keys, **leaves, TABLE: table, CURSOR: cursor}}}

    stated = {"layers_0": {"attention": {INDEX_KEYS: Opened(shapes[INDEX_KEYS], jnp.float32),
                                         INDEX_WINDOWS: Opened(shapes[INDEX_WINDOWS], jnp.float32, per=per)}}}
    kept = kept_rows(store(held, entering + 3), store(latest, entering + 3), jnp.asarray([True, False]),
                     store(held, entering), CallTokens((2, 3)), lambda: stated)["layers_0"]["attention"]
    expected = {name: np.asarray(jax.device_get(leaf)).copy() for name, leaf in latest.items()}
    source = {name: np.asarray(jax.device_get(leaf)) for name, leaf in held.items()}
    # Row 0's slots 6 and 7 in its first page (2), slot 8 first in its second (0); the window slot 7 closed,
    # its first page's second entry. Row 1's token at slot 3 closed its own first window: running, kept.
    for page, offset in ((2, 6), (2, 7), (0, 0)):
        expected[INDEX_KEYS][:, page, offset] = source[INDEX_KEYS][:, page, offset]
    expected[INDEX_WINDOWS][:, 2, 1] = source[INDEX_WINDOWS][:, 2, 1]
    for name in shapes:
        np.testing.assert_array_equal(np.asarray(jax.device_get(kept[name])), expected[name], err_msg=name)


def test_a_retention_of_an_offloaded_pool_moves_its_restored_slots_alone():
    """A retention of each exited row's last pass in a pool a run's bank keeps in host memory
    (`kv_retention.kept_rows` over an offloaded bank, `KVCache.offloaded`), lowered and compiled for a
    compile-only H100, moves an entry at a time between host and device memory: every value it places in
    either memory (`device_put`) is one entry of one layer's page, a key's slot `[1, heads, 1, 1, head_dim]`
    or a slot leaf's entry `[1, 1, 1, 1, width]`, a QSA indexer's raw key's (an entry a slot) and its window's
    (an entry a run of two, `Opened.per`) alike, none a page or a layer's pool (row 17480's review: each token
    read its page twice and wrote it back whole; then a slot leaf's whole page a token)."""
    from jax.core import ShapedArray
    from jax.sharding import NamedSharding, PartitionSpec as P
    from kernel_compile import compiling_for

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kv_cache import CURSOR, INDEX_KEYS, INDEX_WINDOWS, TABLE, Opened
    from dew.nn.kv_retention import CallTokens, kept_rows
    from dew.nn.programs import equations

    layers, heads, pages, size, dim, rows, width, per = 2, 2, 8, 4, 16, 2, 8, 2
    mesh = jax.sharding.Mesh(np.asarray(compile_only_gpus("sm90", 1)), ("rows",))
    host, device = NamedSharding(mesh, P(), memory_kind="pinned_host"), NamedSharding(mesh, P())
    shapes = {"cached_key": (layers, heads, pages, size, dim), INDEX_KEYS: (layers, 1, pages, size, width),
              INDEX_WINDOWS: (layers, 1, pages, size // per, width)}
    bank = {name: jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=host) for name, shape in shapes.items()}
    stated = {"layers_0_1": {"attention": {
        INDEX_KEYS: Opened(shapes[INDEX_KEYS], jnp.bfloat16),
        INDEX_WINDOWS: Opened(shapes[INDEX_WINDOWS], jnp.bfloat16, per=per)}}}
    table = jax.ShapeDtypeStruct((layers, rows, pages // rows), jnp.int32, sharding=device)
    cursor = jax.ShapeDtypeStruct((layers, rows), jnp.int32, sharding=device)
    exited = jax.ShapeDtypeStruct((rows,), jnp.bool_, sharding=device)

    def retained(held, latest, table, cursor, exited):
        def store(pools):
            # A run of two layers' bank (`row_axis`), its table and cursors beside it.
            return {"layers_0_1": {"attention": {**pools, TABLE: table, CURSOR: cursor}}}
        kept = kept_rows(store(held), store(latest), exited, store(held), CallTokens((rows, 1)),
                         lambda: stated)
        return {name: kept["layers_0_1"]["attention"][name] for name in shapes}

    with compiling_for("sm90", mesh):
        traced = jax.jit(retained, out_shardings=host).trace(bank, bank, table, cursor, exited)
        traced.lower().compile()
    # Every value the program places in a memory of its own, at any depth of its loops.
    placed = {tuple(var.aval.shape) for equation in equations(traced.jaxpr)
              if equation.primitive.name == "device_put" for var in equation.outvars
              if isinstance(var.aval, ShapedArray)}
    assert placed == {(1, heads, 1, 1, dim), (1, 1, 1, 1, width)}, placed
