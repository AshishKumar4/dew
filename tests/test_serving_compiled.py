"""A server's own programs compiled for GPUs none of which is held: when each step's launches read its
weights, and which stored picks and refusals they take."""

import collections
import contextlib
import dataclasses
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from kernel_compile import compiling_for
from model_support import initialized
from serving_support import MESHES, placed

from dew.inference import TextGeneration, serving_kernel
from dew.inference.serving import PagedKV, Server
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_names import stacks_depths
from dew.nn.host_memory import on_host
from dew.nn.kernels import generation, options
from dew.nn.kv_cache import KVCache, leaf_name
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
    # Device-resident CUDA decode unrolls short scans (`S <= 8`, `repeats <= 8`) for monolithic graph
    # capture, while admitting prompts (`S > 8`) keep the rolled scan loop with zero invariant work inside.
    assert alike == (None if scan == "plain" or not admitting else []), alike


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


# --- stored picks and refusals ------------------------------------------------------------------------------
