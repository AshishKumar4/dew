"""A server's own programs compiled for GPUs none of which is held: when each step's launches read its
weights, and which stored picks and refusals they take."""

import contextlib
import dataclasses
import functools
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from kernel_compile import compiling_for
from model_support import allocated_cache, initialized

from dew import _cache
from dew._rime import composites
from dew.inference import TextGeneration, serving_kernel
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.inference.serving_programs import Programs
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_names import stacks_depths
from dew.nn.host_memory import on_host
from dew.nn.kernels import generation, options, tuning
from dew.nn.kv_cache import CURSOR, TABLE, KVCache, leaf_name
from dew.sampling import Sampling
from dew.telemetry import hlo

GREEDY = Sampling(temperature=0, pad_token_id=0)


def on_gpus(target: str, devices: int = 1):
    """A mesh of `devices` compile-only GPUs of `target`, and a tree's arrays as shapes replicated on it."""
    mesh = Mesh(np.array(generation.compile_only_gpus(target, devices)), ("data",))
    sharding = NamedSharding(mesh, PartitionSpec())

    def placed(tree):
        return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
            leaf.shape, leaf.dtype, sharding=sharding.with_memory_kind("pinned_host") if on_host(leaf)
            else sharding), tree)

    return mesh, sharding, placed


def bf16_server(model, slots: int, **options) -> Server:
    """A greedy server of `model`'s drawn weights, held in the bf16 its projections read."""
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), initialized(model))
    return Server.from_task(TextGeneration(model, params, sampling=GREEDY), slots=slots, **options)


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
    for `target`."""
    mesh, _, placed = on_gpus(target)
    variables, model, rest = placed(server.variables), server.model, step_rest(server)
    shapes = placed(serving_kernel.joined(server._resident, server._carried))
    with compiling_for(target, mesh):
        formats, _ = serving_kernel.resident_formats(
            model, variables, server.pad_id, server.rows.placement, 1, shapes,
            serving_kernel.state_shardings(
                mesh, shapes, offloaded=any(map(on_host, jax.tree.leaves(shapes)))), None, *rest)
        programs = serving_kernel.decode_programs(formats, None, options.compiler_options())
        size, held = serving_kernel.AdmittedSize(1, serving_kernel.Piece(128)), server.sizes.whole
        (call,) = (server.programs.admitting_calls({size: [held]}) if admitting
                   else [server.programs.decoding_call(held)])
        compiled, _ = serving_kernel.settled_executable(programs[admitting].executable, (
            model, variables, server.pad_id, call.placement, 1, *serving_kernel.split_donated(shapes),
            placed(call.admission), *rest))
    return compiled


@pytest.mark.parametrize("target", ["sm90", "sm100", "sm103"])
def test_a_servers_mixed_admitting_step_over_short_pages_reads_the_pool_through_its_table(target):
    """A server's admitting step of a prompt piece beside its decoding rows (five rows, a span a query), over
    16-key pages, compiled for `target`: its forward reads the pool through its table, each key tile whole
    pages its cp.async row copies gather, on a B200's or B300's 64-row tcgen05 tiles at the swizzle their
    products' halves read (row 19742: at the widest, Mosaic's layout inference found none)."""
    server = bf16_server(wide_decoder(vocab_size=1024, emb_features=1024, max_seq_len=1024), 4, capacity=1024,
                         admission=2, cache=PagedKV(page_size=16, prefix_cache=True))
    # The forward reading the pool through its table takes each row's keys' slots, 1024 a row of five.
    (module,) = hlo.compiled_modules(step_compiled(server, target))
    ops = list(hlo.instructions(module))
    shape = {(each.computation, each.name): (each.proto.shape.element_type, (*each.proto.shape.dimensions,))
             for each in ops}
    table = (4, (5, 1024))  # XLA's S32 (`PrimitiveType`) of five rows' 1024 slots
    launches = [call for call in ops if (call.custom_call_target or "").startswith("mosaic_gpu")]
    assert any(table in [shape[call.computation, at] for at in call.operands] for call in launches), target


@pytest.mark.parametrize("target", ["sm80", "sm90", "sm103"])
def test_a_servers_speculative_step_copies_no_rows_pages_to_verify_a_block(target):
    """A server's decoding step that drafts and verifies blocks of four over 16-key pages, compiled for
    `target`: its verify's queries read the pool through their rows' table, and nothing in the step gathers
    the keys or values of every row (row 19915: each layer copied them, and sorted each slot's document to
    find which a query sees). Nor does it copy a pool of pages to hold it as it was before the draft wrote
    them. It writes the tokens a row keeps into its history once, where no criterion reads one between."""
    from dew.sampling import Speculative

    decoder = wide_decoder(vocab_size=512, emb_features=1024, max_seq_len=1024, num_nextn_predict_layers=1)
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
@pytest.mark.parametrize("target", ["sm90", "sm103"])
def test_a_servers_step_copies_none_of_its_matrices_and_stacks_a_looped_decoders_alone(target, admitting):
    """A server over weights loaded on the host, of more rows than XLA's product takes (16), its step compiled
    for a GPU, no scan named: nothing in it writes a matrix of its weights, which each kernel reads where it
    lies. Its layers scanned by default, every such step, and every one that admits a prompt, copied each of
    them out of its stack first, for the Rime kernels that read them there (row 19991). A step of fewer rows
    on an H100 still turns two a layer (row 20007). A looped decoder's layers, which each pass of its block
    scans, are stacked once, as it loads, and its prediction depths, which none does, lie apart."""
    from dew.nn.backbones.decoder_stack import Loop

    decoder = wide_decoder(num_layers=3, max_seq_len=1024)
    loaded = jax.tree.map(lambda leaf: np.asarray(leaf.astype(jnp.bfloat16)), initialized(decoder))
    looped = decoder.clone(loop=Loop(steps=2), num_nextn_predict_layers=2)
    held = TextGeneration(looped, jax.device_get(initialized(looped, jnp.ones((1, 4), jnp.int32))),
                          sampling=GREEDY).placed
    assert "stages" in held["params"] and not stacks_depths(held, 2)
    server = Server.from_task(TextGeneration(decoder, loaded, sampling=GREEDY), slots=32, capacity=1024)
    matrices = {leaf.shape[-2:] for path, leaf in jax.tree_util.tree_leaves_with_path(server.variables)
                if leaf_name(path) == "kernel"}
    assert matrices
    (module,) = hlo.compiled_modules(step_compiled(server, target, admitting=admitting))
    every = list(hlo.instructions(module))
    fused = {name for each in every if each.opcode == "fusion" for name in each.called}
    copied = [(each.name, tuple(part.dimensions)) for each in every if each.computation not in fused
              and each.opcode in ("copy", "copy-done", "dynamic-slice", "fusion", "async-done")
              for part in each.proto.shape.tuple_shapes or [each.proto.shape]
              if (*part.dimensions[-2:],) in matrices]
    assert not copied, copied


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
        arguments = programs._arguments(programs.over, programs.decoding_call(programs.sizes.whole))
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
        alike = {shape for path, leaf in jax.tree_util.tree_leaves_with_path(server.cache)
                 if leaf_name(path) in (CURSOR, TABLE) for shape in (leaf.shape, leaf.shape[1:])}
        bodies = {name for each in every if each.opcode == "while" for name in each.called
                  if (trips := hlo.while_trips(each.proto.backend_config)) is not None and trips.steps == 3}
        assert bodies and alike
        written = [each.name for each in every if each.computation in bodies and each.opcode == "fusion"
                   for part in each.proto.shape.tuple_shapes or [each.proto.shape]
                   if tuple(part.dimensions) in alike]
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
    """A server of 32 heads of 64 over 64-key pages, its admitting step compiled for an A100: its forward's
    derivation passes over a key tile deeper than a page that two consumers would walk, whose rows mma.sync's
    gathered walk copies by one consumer's alone (`Family.gathers_for`), and launches one it holds (a paged
    server's start raised pricing such a candidate)."""
    decoder = wide_decoder(num_heads=32, num_kv_heads=32, head_dim=64, max_seq_len=1024)
    server = bf16_server(decoder, 1, capacity=1024, admission=1,
                         cache=PagedKV(page_size=64, pages=16, prefix_cache=False))
    (module,) = hlo.compiled_modules(step_compiled(server, "sm80"))
    assert any((each.custom_call_target or "").startswith("mosaic_gpu")
               for each in hlo.instructions(module))


@pytest.mark.skipif(not composites.rime_composites_supported(),
                    reason="this JAX build lowers no composite to Rime's native kernels")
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
            compiled = programs.compiled(programs.over, call)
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
    server's cache holds, so no step writes one for nothing (a bf16 step wrote its values' bound, which only
    the template's paged decode would choose its walk by; an fp32 paged one kept one too, though the template
    takes no fp32 pages), and normed query and key heads cost it no more than one launch a layer. A bf16 paged
    step takes the template, named here."""
    layers, (mesh, _, placed) = 2, on_gpus("sm103")
    paged = {"paged_decode": "template"} if isinstance(layout, PagedKV) and dtype == "bfloat16" else {}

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

    def prefill(weights, rows, settled=False):
        traced.append(settled)
        return {"rows": rows @ weights, "first": rows[:, 0]}

    shapes = jax.ShapeDtypeStruct((4, 8), jnp.float32), jax.ShapeDtypeStruct((2, 4), jnp.float32)
    program = serving_kernel.Dispatched(options.answering(prefill, static_argnums=(2,)), varying=(1,))
    with options.compiled_together():
        beside = program.left(*shapes)
    program.prepared(*shapes)
    for left in (beside, program.left(*shapes)):
        assert {name: leaf.shape for name, leaf in left.items()} == {"rows": (2, 8), "first": (2,)}
    assert traced == [True]


class Unread:
    """A compile that holds no executable, a compile-only client's, so none of its settled reads is known."""

    def runtime_executable(self) -> None:
        return None


@pytest.mark.parametrize(("learns", "stated"), [(True, [True, False, False]),
                                                (False, [True, False, True, False])], ids=["alone", "pooled"])
def test_a_step_refused_its_settled_reads_has_the_next_of_its_kind_compile_once(learns, stated):
    """Two steps of a server's kind whose compile stating their weights settled is refused: the second
    compiles once, stating none, but on a server over several processes, whose compiles must not hang on
    which ended first."""
    refused, tried = Unread(), []

    def compiled(settled: bool) -> Unread:
        tried.append(settled)
        return refused

    settling = serving_kernel.Settling(learns=learns)
    for _ in range(2):
        assert serving_kernel.settled_executable(compiled, (), settling=settling) == (refused, False)
    assert tried == stated


def carried(compiled) -> set[tuple[str, str | None]]:
    """The kernels an executable carries, each with the launch it was made for."""
    from dew.nn.kernels.templates.assembled import binaries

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


def test_a_servers_programs_launch_the_picks_stored_for_their_launches():
    """A server's program (`serving_kernel.Dispatched`), compiled for an A100, launches the config stored for
    one of its launches where its server tunes, alone or as one of a pool, as a program with that config
    pinned does, and its launches' own where it does not, before and after (row 18968: a tuned lowering was
    dropped for the untuned program's executable; row 19117: a pool's steps read none)."""
    from test_tuning import _shapes, loss

    mesh, _, placed = on_gpus("sm80")
    program = options.program(lambda x, branch, scale, gate, up, settled: jax.grad(
        loss, argnums=(0, 1, 2, 3, 4))(x, branch, scale, gate, up), static_argnums=(5,))

    def compiled(**tuned) -> set[tuple[str, str | None]]:
        dispatched = serving_kernel.Dispatched(program, varying=(), **tuned)
        return carried(dispatched.prepared(*placed(_shapes(15)))[0])

    with compiling_for("sm80", mesh):
        with tuning.seen() as found:
            own = compiled()
        launch, pick = next((each, pick) for each in found for pick in usable_picks(each))
        with tuning.pinned({type(launch.op): next(iter(pick))}):
            pinned = compiled()
        with stored_pick(launch, pick):
            read = [compiled(read_picks=True, pooled=pooled) for pooled in (False, True)]
            assert compiled() == own != pinned
    assert read == [pinned, pinned]


def test_the_step_that_lays_a_servers_state_launches_the_pick_stored_for_its_split_decode(monkeypatch):
    """A server's first compile (`resident_formats`), of eight rows of 32768 slots on a B200, whose attention
    runs each head's keys in several launched parts: a config stored for that split launch changes what it
    launches there and no other kernel of the step (row 18968: the pick was read by a lowering that the
    compile dropped, and a pick of a launch in parts is keyed apart from a whole one's)."""
    compile_, compiled = jax.stages.Lowered.compile, []

    def kept(lowered, *arguments, **named):
        compiled.append(compile_(lowered, *arguments, **named))
        return compiled[-1]

    monkeypatch.setattr(jax.stages.Lowered, "compile", kept)
    slots, capacity = 8, 32768
    model = wide_decoder(emb_features=256, num_heads=32, num_kv_heads=8, mlp_features=256,
                         max_seq_len=capacity)
    server = bf16_server(model.with_cache_capacity(64), slots, capacity=64, cache=DenseKV())
    mesh, _, placed = on_gpus("sm100")
    variables, placement, rest = placed(server.variables), server.rows.placement, step_rest(server)
    shapes = placed(jax.eval_shape(functools.partial(
        serving_kernel.opened, model, pad_id=server.pad_id, slots=slots, capacity=capacity,
        plan=placement.plan, impl=server.prng, types=server.programs.types), variables))

    def laid() -> tuple[serving_kernel.Formats, set[tuple[str, str | None]]]:
        """The formats the step that chooses them leaves, and what its executable carries, none where it
        compiled nothing."""
        compiled.clear()
        formats, _ = serving_kernel.resident_formats(
            model, variables, server.pad_id, placement, 1, shapes,
            serving_kernel.state_shardings(mesh, shapes), None, *rest)
        return formats, set().union(*map(carried, compiled[-1:]))

    with compiling_for("sm100", mesh), generation.chosen(decode="template"):
        formats, own = laid()
        program, _ = serving_kernel.decode_programs(formats, None, options.compiler_options())
        with tuning.seen() as found:
            program.lower(model, variables, server.pad_id, placement, 1,
                          *serving_kernel.split_donated(shapes), None, *rest)
        launch = [each for each in found if getattr(each.op, "splits", 1) > 1][-1]
        # A pick's tile is fitted to the walk before it launches, where it may be the server's own again.
        for pick in itertools.islice(usable_picks(launch), 4):
            with stored_pick(launch, pick):
                read = laid()[1]
            if read != own:
                break
    assert {kernel for kernel, _ in read ^ own} == {"attention_forward_split"}, (own, read)


def test_a_pools_spilled_launches_are_one_list_on_every_process(monkeypatch):
    """The launches a pool's compile lowers again are every process's spills together (row 19211): one that
    found none takes the launch its peer reports, of the two configs its program launches alike the one the
    peer names, with the roles that spilled; a spill either process's program launches nowhere is refused on
    both; and a process compiling alone keeps its own list."""
    from kernel_compile import lowered_for
    from test_tuning import _shapes, step

    from dew.nn.kernels import norm_swiglu
    from dew.nn.kernels.templates import refusals, report

    def twice(*given):
        own = step()(*given)
        with tuning.pinned({norm_swiglu.RmsForward: norm_swiglu.RowsConfig(1, 1)}):
            return own, step()(*given)

    lowered = lowered_for(twice, _shapes(15), "sm80")
    spilled = next(first for first, second in itertools.permutations(refusals._launches(lowered), 2)
                   if first[0] == second[0])
    vote = [spilled[0], tuning.encoded(spilled[1]), "kernel", ["consumer"]]

    def beside(peer, lost=False):
        """A pool of this process and one that votes `peer`, and says whether it `lost` a launch."""
        return lambda ours: [ours, peer if isinstance(ours, list) else lost]

    monkeypatch.setattr(jax, "process_count", lambda: 2)
    assert report._agreed_refusals([], lowered, beside([vote])) == [(spilled, ("kernel", ("consumer",)))]
    assert report._agreed_refusals([], lowered, None) == []
    for pool in (beside([["another launch", *vote[1:]]]), beside([vote], lost=True)):
        with pytest.raises(RuntimeError):
            report._agreed_refusals([], lowered, pool)
