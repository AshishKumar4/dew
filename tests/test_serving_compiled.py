"""A server's own programs compiled for GPUs none of which is held: when each step's launches read its
weights, and which stored picks and refusals they take."""

import collections
import contextlib
import contextvars
import dataclasses
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from kernel_compile import compiling_for
from model_support import allocated_cache, initialized
from serving_support import MESHES, placed

from dew import _cache, _records
from dew.inference import TextGeneration, serving_kernel
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.inference.serving_programs import Programs
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_names import stacks_depths
from dew.nn.host_memory import on_host
from dew.nn.kernels import chunked_launch, fla_gdn, generation, options, tuning
from dew.nn.kv_cache import CURSOR, TABLE, KVCache, leaf_name
from dew.sampling import Sampling
from dew.telemetry import hlo
from dew.telemetry.instrumentation import element_type

GREEDY = Sampling(temperature=0, pad_token_id=0)


def on_gpus(target: str, like: Mesh | None = None):
    """A mesh of one compile-only GPU of `target`, or of as many as `like` holds laid as they are, and a
    tree's arrays as shapes on it, each split as it lies on `like`, whole on every device else."""
    if like is None or like.size == 1:
        mesh, like = Mesh(np.array(generation.compile_only_gpus(target, 1)), ("data",)), None
    else:
        gpus = np.array(generation.compile_only_gpus(target, like.size)).reshape(like.devices.shape)
        mesh = Mesh(gpus, like.axis_names, axis_types=like.axis_types)
    whole = NamedSharding(mesh, PartitionSpec())

    def placed(tree):
        def shape(leaf):
            split = like is not None and getattr(getattr(leaf, "sharding", None), "mesh", None) == like
            sharding = NamedSharding(mesh, leaf.sharding.spec) if split else whole
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=(
                sharding.with_memory_kind("pinned_host") if on_host(leaf) else sharding))
        return jax.tree.map(shape, tree)

    return mesh, whole, placed


def bf16_server(model, slots: int, *, mesh: str | None = None, **options) -> Server:
    """A greedy server of `model`'s drawn weights, held in the bf16 its projections read, on a `mesh` of
    `serving_support.MESHES` where given."""
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), initialized(model))
    task = TextGeneration(model, params, sampling=GREEDY)
    return Server.from_task(task if mesh is None else placed(task, MESHES[mesh]()), slots=slots, **options)


def wide_decoder(**fields) -> CausalTransformer:
    """A one-layer bf16 decoder 2048 wide."""
    return CausalTransformer(**{
        "vocab_size": 128, "emb_features": 2048, "num_layers": 1, "num_heads": 16, "num_kv_heads": 4,
        "head_dim": 128, "mlp_features": 2048, "max_seq_len": 256, "dtype": "bfloat16", **fields})


def step_rest(server: Server) -> tuple:
    """What a server's step takes past its weights and state."""
    held = server.programs
    return held.transforms, held.stopping, server.grammar, server.progress, server.sampling.head


def step_compiled(server: Server, target: str, *, admitting: bool = True) -> jax.stages.Compiled:
    """`server`'s step that admits a prompt piece of up to 128 tokens, or the one that admits none, compiled
    for `target`, on as many of its GPUs as the server's mesh holds."""
    mesh, _, placed = on_gpus(target, server.programs.mesh)
    variables, model, rest = placed(server.variables), server.model, step_rest(server)
    shapes = placed(serving_kernel.joined(server._resident, server._carried))
    with compiling_for(target, mesh):
        formats, chosen, _ = serving_kernel.resident_formats(
            model, variables, server.pad_id, server.rows.placement, 1, shapes,
            serving_kernel.state_shardings(
                mesh, shapes, offloaded=any(map(on_host, jax.tree.leaves(shapes)))), None, *rest)
        size, held = serving_kernel.AdmittedSize(1, serving_kernel.Piece(128)), server.sizes.whole
        (call,) = (server.programs.admitting_calls({size: [held]}) if admitting
                   else [server.programs.decoding_call(held)])
        if chosen is not None and not admitting and call.placement == server.rows.placement:
            return chosen.compiled
        programs = serving_kernel.decode_programs(formats, None, options.compiler_options())
        return serving_kernel.Dispatched(programs[admitting]).prepared(
            model, variables, server.pad_id, call.placement, 1, *serving_kernel.split_donated(shapes),
            placed(call.admission), *rest)


def _merged_partials(read, launches, instructions) -> bool:
    """One merge of both fp32 partials from this read, collapsing the split axis."""
    parts = read.shape.tuple_shapes
    if len(parts) != 2 or any(element_type(part) != "f32" for part in parts):
        return False
    values, sums = (tuple(part.dimensions) for part in parts)
    if len(values) != 4 or values[:-1] != sums or sums[-1] <= 1:
        return False
    merged = (sums[:-1] + values[-1:], sums[:-1])
    outputs = {op.id: op.tuple_index for op in instructions.values()
               if op.opcode == "get-tuple-element" and op.operand_ids[0] == read.id}
    return any({outputs[key] for key in launch.operand_ids if key in outputs} == {0, 1}
               and tuple(tuple(part.dimensions) for part in launch.shape.tuple_shapes) == merged
               for launch in launches)


def _table_reads(compiled, pages: int, *, codes: str | None = None,
                 split: bool = False) -> list[tuple[int, int]]:
    """Each Rime decode launch that reads the pool through its page table, `pages` pages a row, as its query's
    rows and queries a row (`[B, T]` of `[B, T, H, D]`), the fewest first: its table the int32 `[B, pages]`
    operand right after its rows' lengths `[B]`, as `rime.attention_decode_*` orders them
    (`composites.attention._decode_operands`), whatever else of that shape it reads (its spans' bounds of a
    tile of `pages` queries); beside the pool's `codes` where specified, and with `split` one whose partials
    feed another launch in the same compiled computation."""
    (module,) = hlo.compiled_modules(compiled)
    reads = []
    for computation in hlo.computations_held(module):
        instructions = {op.id: op for op in computation.instructions}
        launches = [op for op in computation.instructions if op.custom_call_target == "__rime$kernel"]
        for read in launches:
            operands = [instructions[key].shape for key in read.operand_ids]
            if codes is not None and not any(element_type(arg) == codes for arg in operands):
                continue
            if len(operands[0].dimensions) != 4:
                continue
            rows, queries = operands[0].dimensions[:2]
            tabled = any(element_type(lengths) == element_type(table) == "s32"
                         and tuple(lengths.dimensions) == (rows,) and tuple(table.dimensions) == (rows, pages)
                         for lengths, table in itertools.pairwise(operands))
            if tabled and (not split or _merged_partials(read, launches, instructions)):
                reads.append((rows, queries))
    return sorted(reads)


def _reads_through_its_table(compiled, pages: int, rows: int, piece: int) -> None:
    """`compiled` reads the pool through its table for its `rows` decoding rows, one query each, and in one
    launch more for the `piece` queries it admits (none where 0), whatever tiles that launch takes them in."""
    reads = _table_reads(compiled, pages)
    assert [read for read in reads if read[1] == 1] == [(rows, 1)], reads
    assert [count * queries for count, queries in reads if queries > 1] == ([piece] if piece else []), reads


@pytest.mark.parametrize("target, width, mesh, admitting, rows", [
    ("sm90", 128, None, True, 4), ("sm100", 128, None, True, 4), ("sm103", 128, None, True, 4),
    pytest.param("sm90", 96, "tensor", True, 2, marks=pytest.mark.mesh(devices=4)),
    pytest.param("sm90", 96, "tensor", False, 2, marks=pytest.mark.mesh(devices=4))])
def test_a_servers_mixed_admitting_step_over_short_pages_reads_the_pool_through_its_table(
        target, width, mesh, admitting, rows):
    """With 16-key pages one launch reads the decoding rows' one query each, as a step that admits none does,
    and another the 128-token prompt's, in whatever tiles the launch takes them: beside them each row's one
    query took a tile, whose padding the step wrote and read. Each shard sees its two rows and, on admission,
    the prompt. Width 96 exercises uneven slots. Only one token per slot reaches the vocabulary head, the
    prompt's end replacing its slot."""
    model = wide_decoder(vocab_size=640, emb_features=1024, head_dim=width, max_seq_len=1024)
    server = bf16_server(model, 4, mesh=mesh, capacity=1024, admission=2,
                         cache=PagedKV(page_size=16, prefix_cache=True))
    step = step_compiled(server, target, admitting=admitting)
    _reads_through_its_table(step, 1024 // 16, rows, 128 if admitting else 0)
    if mesh is None:
        (module,) = hlo.compiled_modules(step)
        shapes = [tuple(part.dimensions) for each in hlo.instructions(module)
                  for part in each.proto.shape.tuple_shapes or [each.proto.shape]]
        scored = {math.prod(shape[:-1]) for shape in shapes if shape and shape[-1] == model.vocab_size}
        assert max(scored - {model.emb_features}) == 4, scored


@pytest.mark.parametrize("target", ["sm80", "sm90", "sm103"])
def test_a_servers_speculative_step_copies_no_rows_pages_to_verify_a_block(target):
    """A server's decoding step that drafts and verifies blocks of four over 16-key pages, compiled for
    `target`: its verify's queries read the pool through their rows' table, as do those that hand the block's
    states from one prediction depth to the next, and nothing in the step gathers the keys or values of every
    row (row 19915: each layer copied them, and sorted each slot's document to find which a query sees; row
    20224: so did each depth but the last). Nor does it copy a pool of pages to hold it as it was before the
    draft wrote them. It writes the tokens a row keeps into its history once, where no criterion reads one
    between."""
    from dew.sampling import Speculative

    decoder = wide_decoder(vocab_size=512, emb_features=1024, max_seq_len=1024, num_nextn_predict_layers=2)
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16),
                          initialized(decoder, jnp.ones((1, 4), jnp.int32)))
    policy = dataclasses.replace(GREEDY, strategy=Speculative(block=4))
    server = Server.from_task(TextGeneration(decoder, params, sampling=policy), slots=4, capacity=1024,
                              cache=PagedKV(page_size=16, prefix_cache=False))
    (module,) = hlo.compiled_modules(step_compiled(server, target, admitting=False))
    slots = 4 * 1024
    least = {"sort": slots, "gather": slots * decoder.num_kv_heads * decoder.head_dim}
    copied = [(each.name, tuple(part.dimensions)) for each in hlo.instructions(module) if each.opcode in least
              for part in each.proto.shape.tuple_shapes or [each.proto.shape]
              if math.prod(part.dimensions) >= least[each.opcode]]
    assert not copied, copied
    written = [each.name for each in hlo.instructions(module)
               if each.opcode == "scatter" and tuple(each.proto.shape.dimensions) == (4, 2 * 1024)]
    assert 0 < len(written) <= 2, written
    pools = {leaf.shape for path, leaf in jax.tree_util.tree_leaves_with_path(server.cache)
             if leaf_name(path) in ("cached_key", "cached_value")}
    kept = [each.name for each in hlo.instructions(module)
            if each.opcode == "copy" and tuple(each.proto.shape.dimensions) in pools]
    assert pools and not kept, (pools, kept)


@pytest.mark.parametrize("admitting", [False, True], ids=["drawing", "admitting"])
def test_a_b300_servers_speculative_step_over_fp8_pages_of_64_keys_reads_them_on_rimes_launch(admitting):
    """A B300 drafting and verifying blocks of four reads both the FP8 codes and their page table."""
    from dew.sampling import Speculative

    decoder = wide_decoder(vocab_size=512, emb_features=1024, max_seq_len=1024, num_layers=4,
                           num_nextn_predict_layers=3)
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16),
                          initialized(decoder, jnp.ones((1, 5), jnp.int32)))
    policy = dataclasses.replace(GREEDY, strategy=Speculative(block=4))
    server = Server.from_task(TextGeneration(decoder, params, sampling=policy), slots=4, capacity=1024,
                              cache=PagedKV(layout=KVCache(page_size=64, quantized="float8_e4m3fn"),
                                            prefix_cache=False))
    # Rime's launch is the contract: a B300's prefill default is cuDNN's (`REFERENCES`).
    with generation.chosen(attention="rime"):
        step = step_compiled(server, "sm103", admitting=admitting)
    assert _table_reads(step, 1024 // 64, codes="f8e4m3fn")


def test_a_two_gpu_servers_decode_step_launches_rimes_split_kv():
    """After data sharding over two B300s each device reads its two rows and merges a split decode."""
    decoder = wide_decoder(vocab_size=512, emb_features=1024, max_seq_len=1024, num_layers=2)
    server = bf16_server(decoder, 4, mesh="groups", capacity=1024,
                         cache=PagedKV(page_size=64, prefix_cache=False))
    step = step_compiled(server, "sm103", admitting=False)
    assert (2, 1) in _table_reads(step, 1024 // 64, split=True)


def launched_alike(every: list[hlo.Instruction], steps: int) -> list[str] | None:
    """What the loop of `steps` among a module's instructions launches in each step though every step's is the
    same, made of what the loop carries unchanged, alone or beside what is made of nothing (a fill of its own
    is written where it is read, and left out); None without the loop."""
    held = collections.defaultdict(list)
    for each in every:
        held[each.computation].append(each)
    for loop in every:
        trips = hlo.while_trips(loop.proto.backend_config) if loop.opcode == "while" else None
        if trips is None or trips.steps != steps:
            continue
        # The body is the one of the two whose root is the loop's own state, a tuple.
        body, = (held[name] for name in loop.called if held[name][-1].proto.shape.tuple_shapes)
        named, (root,) = {each.name: each for each in body}, (each for each in body if each.root)
        made = {each.name for each in body if not each.operands and each.opcode != "parameter"}
        same = {name for place, name in enumerate(root.operands)
                if named[name].opcode == "get-tuple-element" and named[name].proto.tuple_index == place}
        for each in body:
            if each.name not in same and same.intersection(each.operands) and same | made >= {*each.operands}:
                same.add(each.name)
        return [each.name for each in body if each.name in same
                and each.opcode in ("fusion", "custom-call", "copy", "reduce", "sort")]
    return None


@pytest.mark.parametrize("admitting", [False, True], ids=["drawing", "admitting"])
@pytest.mark.parametrize("target", ["sm90", "sm103"])
@pytest.mark.parametrize("scan", ["plain", None])
def test_a_servers_step_copies_none_of_its_matrices_and_stacks_a_looped_decoder_as_it_loads(
        target, admitting, scan):
    """A server over weights loaded on the host, of more rows than XLA's product takes (16), its step compiled
    for a GPU, its layers scanned, as they are by default, or apart: nothing in it writes a matrix of its
    weights, which each kernel reads where it lies. Scanned, every such step, and every one that admits a
    prompt, copied each of them out of its stack first, for the Rime kernels that read them there (row 19991).
    A step of fewer rows on an H100 still turns two a layer (row 20007). Nor does its loop launch what every
    layer works out alike: one that admits worked out each row's furthest key in every layer. A looped
    decoder's layers, which each pass of its block scans, and its prediction depths are stacked once, as it
    loads."""
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels import generation

    decoder = wide_decoder(num_layers=3, max_seq_len=1024)
    loaded = jax.tree.map(lambda leaf: np.asarray(leaf.astype(jnp.bfloat16)), initialized(decoder))
    looped = decoder.clone(loop=Loop(steps=2), num_nextn_predict_layers=2)
    held = TextGeneration(looped, jax.device_get(initialized(looped, jnp.ones((1, 4), jnp.int32))),
                          sampling=GREEDY).placed
    assert "stages" in held["params"] and stacks_depths(held, 2)
    with contextlib.nullcontext() if scan is None else generation.chosen(layer_scan=scan):
        server = Server.from_task(TextGeneration(decoder, loaded, sampling=GREEDY), slots=32, capacity=1024)
        step = step_compiled(server, target, admitting=admitting)
    matrices = {leaf.shape[-2:] for path, leaf in jax.tree_util.tree_leaves_with_path(server.variables)
                if leaf_name(path) == "kernel"}
    assert matrices and ("stages" in server.variables["params"]) == (scan is None)
    (module,) = hlo.compiled_modules(step)
    every = list(hlo.instructions(module))
    fused = {name for each in every if each.opcode == "fusion" for name in each.called}
    copied = [(each.name, tuple(part.dimensions)) for each in every if each.computation not in fused
              and each.opcode in ("copy", "copy-done", "dynamic-slice", "fusion", "async-done")
              for part in each.proto.shape.tuple_shapes or [each.proto.shape]
              if (*part.dimensions[-2:],) in matrices]
    assert not copied, copied
    alike = launched_alike(every, decoder.num_layers)
    assert alike == (None if scan == "plain" else []), alike


@pytest.mark.parametrize("target", ["sm90", "sm103"])
def test_a_servers_decode_step_reads_a_served_fp8_mixtures_experts_where_their_stacks_lie(target):
    """A server of a mixture quantized for serving, FP8 weights alone (Qwix's post-training quantization),
    its decode step compiled for `target`: Rime's launches read every layer's expert codes where their stacks
    hold them (`expert_rules.ruled_product`), and nothing in the step makes a layer's bank or a stack of them
    (row 1346's cost: a served decode's scan cut each layer's codes out of their stack and widened them into a
    bfloat16 bank, every layer, every step)."""
    from dew.nn.backbones.decoder_block import Mixture
    from dew.quantization import Quantization

    decoder = wide_decoder(num_layers=2, emb_features=256, mlp_features=512, num_heads=4, num_kv_heads=2,
                           mixture=Mixture(experts=4, top_k=2))
    loaded = jax.tree.map(lambda leaf: np.asarray(leaf.astype(jnp.bfloat16)), initialized(decoder))
    task = TextGeneration(decoder, loaded, sampling=GREEDY).quantized(
        Quantization(dtype="fp8", weight_only=True, patterns=("layers_[0-9]+/mlp/experts",)))
    server = Server.from_task(task, slots=32, capacity=256)
    (module,) = hlo.compiled_modules(step_compiled(server, target, admitting=False))
    every = list(hlo.instructions(module))
    named = {each.name: each for each in every}
    fused = {name for each in every if each.opcode == "fusion" for name in each.called}
    # A layer's bank of each projection, `[experts, in, out]`, or the two layers' stack of them, made, as it
    # stacks or as a launch reads it (`[layers * experts, in, out]`).
    banks = {(4, 256, 512), (4, 512, 256), (8, 256, 512), (8, 512, 256)}
    made = [each.name for each in every if each.computation not in fused
            and each.opcode in ("copy", "copy-done", "dynamic-slice", "fusion", "async-done", "concatenate")
            for part in each.proto.shape.tuple_shapes or [each.proto.shape]
            if tuple(part.dimensions[-3:]) in banks]
    assert not made, made
    read = {tuple(named[operand].proto.shape.dimensions) for each in every
            if each.custom_call_target == "__rime$kernel" for operand in each.operands if operand in named}
    assert {(8, 256, 512), (8, 512, 256)} <= read, read


def loaded_server(depths: int, cache: DenseKV | PagedKV | None = None) -> Server:
    """A server of a three-layer decoder whose weights lie on the host, as a load holds them, drafting blocks
    of eight where it has prediction `depths`, over `cache`, small pages where None."""
    from dew.sampling import Speculative

    decoder = wide_decoder(num_layers=3, max_seq_len=1024, num_nextn_predict_layers=depths)
    loaded = jax.tree.map(lambda leaf: np.asarray(leaf.astype(jnp.bfloat16)),
                          initialized(decoder, jnp.ones((1, depths + 2), jnp.int32)))
    policy = dataclasses.replace(GREEDY, strategy=Speculative(block=8)) if depths else GREEDY
    return Server.from_task(TextGeneration(decoder, loaded, sampling=policy), slots=4, capacity=1024,
                            admission=1, cache=cache or PagedKV(page_size=16, prefix_cache=False))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_servers_step_holds_a_prediction_depths_program_once_however_many_depths():
    """A server over loaded weights that drafts blocks of eight: its step holds no more products with four
    prediction depths than with two. Each of the seven drafts and each depth's reseed was a copy of its own of
    the depth's block, traced, lowered and compiled apart: of a step at four depths, half (row 19915)."""
    def products(depths: int) -> int:
        programs = loaded_server(depths).programs
        step, _ = serving_kernel.decode_programs(programs.over.formats, None, options.compiler_options())
        arguments = programs._arguments(programs.decoding_call(programs.sizes.whole))
        return step.lower(*arguments).as_text().count("dot_general")

    assert 0 < products(4) <= products(2)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize(("admitting", "depths"), [(False, 0), (True, 0), (False, 3)],
                         ids=["decoding", "admitting", "drafting"])
def test_a_scanned_servers_step_reads_each_layers_pages_where_the_pool_holds_them(admitting, depths):
    """A server over weights loaded on the host, whose runs of like layers its steps scan, and its like
    prediction depths a block drafts through, compiled for an H100: no launch writes one layer's keys or
    values whole, which each kernel reads in the run's bank at the loop's own counter. By an index fetched
    from an array each layer's page pool was copied out every step, however few tokens the step drew (row
    19928). Nor does the loop over its layers write their cursors or page tables, one for them all, which
    each layer sliced out and wrote back, or what it reads of them: how many slots each row reads, clamped
    again for each layer in its kernel's call (row 19915)."""
    server = loaded_server(depths)
    banks = {leaf.shape for path, leaf in jax.tree_util.tree_leaves_with_path(server.cache)
             if leaf_name(path) in ("cached_key", "cached_value")}
    assert banks and all(shape[0] == 3 for shape in banks), banks
    (module,) = hlo.compiled_modules(step_compiled(server, "sm90", admitting=admitting))
    every = list(hlo.instructions(module))
    fused = {name for each in every if each.opcode == "fusion" for name in each.called}
    layers = {math.prod(shape[1:]) for shape in banks}
    copied = [(each.name, tuple(part.dimensions)) for each in every if each.computation not in fused
              and each.opcode in ("copy", "dynamic-slice", "fusion")
              for part in each.proto.shape.tuple_shapes or [each.proto.shape]
              if math.prod(part.dimensions) in layers]
    assert not copied, copied
    if not depths:  # Each depth keeps a cursor and a table of its own.
        alike = {
            (f"{'s' if np.issubdtype(leaf.dtype, np.signedinteger) else 'u'}{leaf.dtype.itemsize * 8}", shape)
            for path, leaf in jax.tree_util.tree_leaves_with_path(server.cache)
            if leaf_name(path) in (CURSOR, TABLE) for shape in (leaf.shape, leaf.shape[1:])
        }
        bodies = {name for each in every if each.opcode == "while" for name in each.called
                  if (trips := hlo.while_trips(each.proto.backend_config)) is not None and trips.steps == 3}
        assert bodies and alike
        written = [each.name for each in every if each.computation in bodies and each.opcode == "fusion"
                   for part in each.proto.shape.tuple_shapes or [each.proto.shape]
                   if (element_type(part), tuple(part.dimensions)) in alike]
        assert not written, written


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize(("depths", "cache"), [
    (0, DenseKV(KVCache(offloaded=True))), (3, PagedKV(layout=KVCache(page_size=16, offloaded=True)))],
    ids=["decoding", "drafting"])
def test_a_scanned_servers_step_over_a_cache_in_host_memory_compiles_for_an_h100(depths, cache):
    """A server over loaded weights whose cache lies in host memory (`KVCache.offloaded`), its step compiled
    for an H100, a block's drafts through like prediction depths among it: each layer's keys and values are
    brought over by the scan's own index, behind the barrier that keeps them a layer's slice. By the count a
    loop carries, by which it reads what lies on the device, XLA fails to compile it."""
    server = loaded_server(depths, cache)
    assert any(on_host(leaf) for leaf in jax.tree.leaves(server.cache))
    (module,) = hlo.compiled_modules(step_compiled(server, "sm90", admitting=False))
    assert any(each.opcode == "while" for each in hlo.instructions(module))


def test_an_a100_servers_admitting_step_over_pages_shallower_than_a_two_consumer_tile_compiles():
    """A server of 32 heads of 64 over 64-key pages, its admitting step compiled for an A100: its attention
    compiles, Rime's launches reading the pool through its table, 1024 slots of 64 an item, the row's one
    query and the piece's 128 (a paged server's start raised pricing a key tile deeper than a page)."""
    decoder = wide_decoder(num_heads=32, num_kv_heads=32, head_dim=64, max_seq_len=1024)
    server = bf16_server(decoder, 1, capacity=1024, admission=1,
                         cache=PagedKV(page_size=64, pages=16, prefix_cache=False))
    _reads_through_its_table(step_compiled(server, "sm80"), 1024 // 64, 1, 128)


@pytest.mark.parametrize("target", ["sm80", "sm90", "sm100"])
@pytest.mark.parametrize("heads, kv_heads", [(8, 2), (16, 4)])
def test_a_servers_admitting_step_of_narrow_heads_over_short_pages_reads_the_pool_through_its_table(
        target, heads, kv_heads):
    """A server of 64-wide heads, grouped over fewer key heads, over 16-key pages: its admitting step compiled
    for `target` reads the pool through its table, Rime's launches over each row's pages, 1024 slots of 16 an
    item: the four rows' one query each and the piece's 128 tokens, in whatever tiles each launch takes."""
    decoder = wide_decoder(num_heads=heads, num_kv_heads=kv_heads, head_dim=64, max_seq_len=1024)
    server = bf16_server(decoder, 4, capacity=1024, admission=1,
                         cache=PagedKV(page_size=16, prefix_cache=False))
    _reads_through_its_table(step_compiled(server, target), 1024 // 16, 4, 128)


def test_a_servers_admitting_step_under_a_kernel_named_besides_rimes_reads_no_work_list():
    """A server's admitting step over 16-key pages compiled for an A100 under a run naming XLA's attention
    (`generation.chosen`), a kernel besides Rime's: no Rime work list reads its pool, the call's own route
    taking the step."""
    decoder = wide_decoder(num_heads=8, num_kv_heads=2, head_dim=64, max_seq_len=1024)
    server = bf16_server(decoder, 4, capacity=1024, admission=1,
                         cache=PagedKV(page_size=16, prefix_cache=False))
    with generation.chosen(attention="xla"):
        assert _table_reads(step_compiled(server, "sm80"), 1024 // 16) == []


def test_a_server_named_on_rimes_gemms_starts_and_admits_over_its_weights_as_stored():
    """A bf16 server's programs opened for a B300, as a server opens them (`Programs.open`), under
    `grouped_matmul="rime"`: the step that admits a prompt takes each dense matrix in the order a checkpoint
    stores it, and nothing in it reads one but the Rime GEMM of its product, so no step copies, turns or
    casts a weight first (rows 19791, 19874)."""
    server = bf16_server(wide_decoder(emb_features=1024, mlp_features=1024), 2, capacity=256, admission=1)
    mesh, _, placed = on_gpus("sm103")
    variables, held = placed(server.variables), server.programs
    with compiling_for("sm103", mesh), generation.chosen(grouped_matmul="rime"):
        programs = Programs(
            server.model, variables, server.sizes, slots=2, pad_id=server.pad_id, head=server.sampling.head,
            transforms=held.transforms, stopping=held.stopping, grammar=server.grammar,
            progress=server.progress, precision=None, mesh=mesh, apart=None, context=None)
        with programs.context():
            programs.open(server.model, programs.shapes(server.model, variables), variables)
            size = serving_kernel.AdmittedSize(1, serving_kernel.Piece(128))
            (call,) = programs.admitting_calls({size: ()})
            compiled = programs.compiled(call)
    assert compiled is not None
    (module,) = hlo.compiled_modules(compiled)
    step = [each for each in hlo.instructions(module) if each.entry]
    stored = {(leaf.shape, (1, 0)) for path, leaf in jax.tree_util.tree_leaves_with_path(variables)
              if leaf_name(path) == "kernel"}
    taken = {each.name: held for each in step if each.opcode == "parameter" and (
        held := ((*each.proto.shape.dimensions,), (*each.proto.shape.layout.minor_to_major,)))[0] in {
            shape for shape, _ in stored}}
    read = sorted((each.custom_call_target or each.opcode, taken[operand])
                  for each in step for operand in each.operands if operand in taken)
    assert read == [("__rime$kernel", matrix) for matrix in sorted(stored)], read


@pytest.mark.parametrize("dtype, layout", [
    ("bfloat16", DenseKV()), ("float32", PagedKV(page_size=16, pages=4)),
    ("bfloat16", PagedKV(page_size=16, pages=4))], ids=["bf16", "fp32, paged", "bf16, paged"])
def test_a_servers_step_keeps_no_leaf_no_step_reads_and_norms_its_heads_in_one_launch(dtype, layout):
    """A one-row server's decode step compiled for a B300: its next token's logits read every leaf the
    server's cache holds, so no step writes one for nothing (its values' bound, which no decode reads), and
    normed query and key heads cost it no more than one launch a layer. A bf16 paged step takes Rime's paged
    decode, named here."""
    layers, (mesh, _, placed) = 2, on_gpus("sm103")
    paged = {"paged_decode": "rime"} if isinstance(layout, PagedKV) and dtype == "bfloat16" else {}

    def compiled(qk_norm):
        model = CausalTransformer(vocab_size=128, emb_features=256, num_layers=layers, num_heads=4,
                                  head_dim=64, mlp_features=512, max_seq_len=64, dtype=dtype, qk_norm=qk_norm)
        params = jax.tree.map(lambda leaf: leaf.astype(dtype), initialized(model))
        model = Server.from_task(TextGeneration(model, params, sampling=GREEDY), slots=1, capacity=64,
                                 cache=layout).model

        def logits(params, cache, ids):
            return model.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])[0]

        with compiling_for("sm103", mesh), generation.chosen(**paged):
            cache = jax.eval_shape(lambda params: allocated_cache(model, params, 1), params)
            arguments = placed((params, cache, jax.ShapeDtypeStruct((1, 1), jnp.int32)))
            (module,) = hlo.compiled_modules(jax.jit(logits, keep_unused=True).lower(*arguments).compile())
        return arguments, list(hlo.instructions(module))

    arguments, step = compiled(qk_norm=True)
    names = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(arguments)]
    read = {operand for each in step for operand in each.operands}
    unread = [names[each.proto.parameter_number] for each in step
              if each.opcode == "parameter" and each.entry and each.name not in read]
    assert not unread, unread

    def launched(step):
        return sum(each.entry and each.opcode in ("fusion", "custom-call") for each in step)

    assert launched(step) - launched(compiled(qk_norm=False)[1]) <= layers


# --- stored picks and refusals ------------------------------------------------------------------------------

def test_a_prefill_states_the_rows_it_leaves_with_no_trace_of_its_own():
    """The rows a prefill on a mesh of its own leaves, whose shapes the step that seats them compiles from:
    its lowering states them, in the block that compiles both, and then its executable (`Dispatched.left`), so
    its function is traced once. Each size of an admission traced the model again for them."""
    traced = []

    def prefill(weights, rows):
        traced.append(rows.shape)
        return {"rows": rows @ weights, "first": rows[:, 0]}

    shapes = jax.ShapeDtypeStruct((4, 8), jnp.float32), jax.ShapeDtypeStruct((2, 4), jnp.float32)
    program = serving_kernel.Dispatched(options.answering(prefill), varying=(1,))
    with options.compiled_together():
        beside = program.left(*shapes)
    program.prepared(*shapes)
    for left in (beside, program.left(*shapes)):
        assert {name: leaf.shape for name, leaf in left.items()} == {"rows": (2, 8), "first": (2,)}
    assert traced == [shapes[1].shape]


def carried(compiled) -> set[tuple[str, str | None]]:
    """The kernels an executable carries, each with the launch it was made for."""
    from dew.nn.kernels.assembled import binaries

    return {(each.kernel, each.launch) for each in binaries(compiled)}


def usable_picks(launch):
    """Each config of `launch` but its own that a stored timing may pick for it, in one order on every run: a
    launch's configs are a set."""
    import tokamax

    from dew.nn.kernels import tuning_run

    for config in sorted(launch.keyed.autotuning_configs, key=repr):
        timed = tuning.Timings({config: tokamax.BenchmarkData(
            compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(1.0,), metadata={})})
        if config != launch.config and (pick := tuning_run._usable(timed, [launch])) is not None:
            yield pick


@contextlib.contextmanager
def stored_pick(launch, pick):
    """`pick` stored for `launch` within the block."""
    from dew.nn.kernels import tuning_run

    stored = launch.op.get_autotuning_cache(tuning_run._mesh_kind(launch.placed))
    key = launch.keyed.autotuning_cache_key
    stored[key] = pick
    _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)
    try:
        yield
    finally:
        del stored[key]
        _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)


@dataclasses.dataclass(frozen=True)
class _TwoTiled(fla_gdn.KktSolve):
    """fla's kkt solve (`fla_gdn.KktSolve`) offering a tuning run its heuristic and the next config its relief
    steps to (`Relieved.relief`): a launch a stored pick may move off its own config, which no port's launch
    offers (each offers its heuristic alone)."""

    def variants(self, ba):
        return self.relief(ba, ba.heuristics_config)[:2]


def _two_tiled(k, g, beta):
    """`_TwoTiled`'s launch over a row's own chunks, `k` `[B, T, H, K]`, `g` and `beta` `[B, T, HV]`."""
    return chunked_launch.spanned(_TwoTiled(), k, g, None, beta, chunk=64, spans=None, sub=16,
                                  interpret=not generation.cuda_at_least(8, 0))


def test_a_servers_programs_launch_the_picks_stored_for_their_launches():
    """A server's program (`serving_kernel.Dispatched`), compiled for an A100, launches the config stored for
    one of its launches where its server tunes, alone or as one of a pool, as a program with that config
    pinned does, and its launches' own where it does not, before and after (row 18968: a tuned lowering was
    dropped for the untuned program's executable; row 19117: a pool's steps read none)."""
    mesh, _, placed = on_gpus("sm80")
    program = options.program(_two_tiled)
    shapes = (jax.ShapeDtypeStruct((1, 64, 1, 64), jnp.bfloat16),
              jax.ShapeDtypeStruct((1, 64, 2), jnp.float32), jax.ShapeDtypeStruct((1, 64, 2), jnp.bfloat16))

    def compiled(**tuned) -> set[tuple[str, str | None]]:
        dispatched = serving_kernel.Dispatched(program, varying=(), **tuned)
        return carried(dispatched.prepared(*placed(shapes)))

    with compiling_for("sm80", mesh):
        with generation.seen() as found:
            own = compiled()
        launch, pick = next((each, pick) for each in found for pick in usable_picks(each))
        with tuning.pinned({type(launch.op): next(iter(pick))}):
            pinned = compiled()
        with stored_pick(launch, pick):
            read = [compiled(read_picks=True, pooled=pooled) for pooled in (False, True)]
            assert compiled() == own != pinned
    assert read == [pinned, pinned]


def test_a_pools_spilled_launches_are_one_list_on_every_process(monkeypatch):
    """The launches a pool's compile lowers again are every process's spills together (row 19211): one that
    found none takes the launch its peer reports, of the two configs its program launches alike the one the
    peer names, with the roles that spilled; a spill either process's program launches nowhere is refused on
    both; and a process compiling alone keeps its own list."""
    from kernel_compile import lowered_for
    from test_tuning import _shapes, relief, step, traced

    from dew.nn.kernels import refusals, report

    # The memory walk's launch at another config than its own (its relief's next), beside its own.
    state = next(launch for launch in traced(64) if isinstance(launch.op, fla_gdn.ChunkFwdH))
    other = relief(state)[1]

    opaque = contextvars.ContextVar("serving_client")
    client = jax.make_user_context()

    def lowered_spill(*, split=False):
        def twice(*given):
            own = step()(*given)
            with tuning.pinned({fla_gdn.ChunkFwdH: other}):
                first = step()(*given)
                with _records.scoped(opaque, object()) if split else contextlib.nullcontext():
                    return own, first, step()(-given[0], *given[1:])

        program = lowered_for(twice, _shapes(64), "sm80")
        launches = refusals._launches(program)
        identities = {key for key, config in launches if config != other}
        return program, next((key, cfg) for key, cfg in launches if cfg == other and key in identities)

    with jax.default_matmul_precision("default"), client(1):
        lowered, spilled = lowered_spill()
    with jax.default_matmul_precision("default"), client(2):
        peer, peer_spill = lowered_spill()
    with jax.default_matmul_precision("highest"), client(1):
        changed, different = lowered_spill()
    assert different[0] != spilled[0]

    # A caller's opaque context may differ on every rank. Exchange its launch by site in
    # the common program, resolving the refusal to the matching config of the local launch.
    with jax.default_matmul_precision("default"), _records.scoped(opaque, object()):
        first, sending = lowered_spill()
        separated, partial = lowered_spill(split=True)
    with jax.default_matmul_precision("default"), _records.scoped(opaque, object()):
        second, receiving = lowered_spill()
    assert sending[0] != receiving[0]
    clean = lowered_for(lambda x: x + 1, (jax.ShapeDtypeStruct((64,), jnp.float32),), "sm80")

    def beside(peer, lost=False):
        """A pool of this process and one that votes `peer`, and says whether it `lost` a launch."""
        return lambda ours: [ours, peer if isinstance(ours, list) else lost]

    monkeypatch.setattr(jax, "process_count", lambda: 2)
    refusal = ("kernel", ("consumer",))

    def sent(program, key, *, additional=()):
        votes = []

        def gathered(ours):
            if isinstance(ours, list):
                votes.extend(ours)
            return [ours]

        agreed = report._Sites(program).agreed([(key, refusal)], gathered, set())
        assert set(agreed) == {(alias, refusal) for alias in (key, *additional)}
        return votes

    portable, local = sent(lowered, spilled), sent(first, sending)
    assert not report._Sites(lowered).agreed([], None, set())
    for program, key, votes in ((lowered, spilled, portable), (peer, peer_spill, portable),
                                (second, receiving, local),
                                (lowered, spilled, local), (first, sending, portable)):
        assert set(report._Sites(program).agreed([], beside(votes), set())) == {(key, refusal)}
    aliases = {key for key in refusals._launches(separated) if key[1] == other}
    another, = aliases - {partial}
    split_vote = sent(separated, partial, additional=(another,))
    assert set(report._Sites(first).agreed([], beside(split_vote), set())) == {(sending, refusal)}
    assert set(report._Sites(separated).agreed([], beside(local), set())) == {
        (key, refusal) for key in aliases}
    for program, pool in ((changed, beside(portable)), (lowered, beside(portable, lost=True))):
        with pytest.raises(RuntimeError):
            report._Sites(program).agreed([], pool, set())

    # A peer alone spills on the replacement's isolated compile. Both local aliases
    # must still remember the rejected tile once the third program is kept.
    initial, = [key for key in refusals._launches(lowered) if key[0] == spilled[0] and key != spilled]
    votes = iter((sent(lowered, initial), split_vote))
    replacements = iter((separated, clean))

    def pooled(ours):
        return [ours, next(votes, [])] if isinstance(ours, list) else [ours, ours]

    with refusals.scope():
        report.kept(lowered, relower=lambda: next(replacements), pool_gather=pooled, read=lambda _: [])
        held = {(identity, config): kernels for identity, config, kernels in refusals.refusal_snapshot()}
        assert all(refusal in held[key] for key in aliases | {initial})

    # A pinned tile still spills when its caller installs a fresh opaque context on every trace.
    # The second lowering has new aliases, but the same physical launches, so keep the first.
    with refusals.scope():
        retraces = iter((separated, second))
        kept = []
        report.kept(first, relower=lambda: next(retraces), pool_gather=beside(local),
                    read=lambda _: [], kept_from=kept)
        assert kept == [first]
        assert not refusals.refusal_snapshot()
        assert {sending, *aliases} <= refusals._kept()
