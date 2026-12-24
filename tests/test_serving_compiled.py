"""A server's own programs compiled for GPUs none of which is held: when each step's launches read its
weights, and which stored picks and refusals they take."""

import contextlib
import itertools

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
from dew.nn.kernels import generation, options, tuning
from dew.nn.kv_cache import leaf_name
from dew.nn.sharding import FORWARD, placing, whole
from dew.sampling import Sampling
from dew.telemetry import hlo
from dew.training import MeshSpec

GREEDY = Sampling(temperature=0, pad_token_id=0)


def on_gpus(target: str, devices: int = 1):
    """A mesh of `devices` compile-only GPUs of `target`, and a tree's arrays as shapes replicated on it."""
    mesh = Mesh(np.array(generation.compile_only_gpus(target, devices)), ("data",))
    sharding = NamedSharding(mesh, PartitionSpec())

    def placed(tree):
        return jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding), tree)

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


def admitting_compiled(server: Server, target: str) -> jax.stages.Compiled:
    """`server`'s step that admits a prompt piece of up to 128 tokens, compiled for `target`."""
    mesh, _, placed = on_gpus(target)
    variables, model, rest = placed(server.variables), server.model, step_rest(server)
    shapes = placed(serving_kernel.joined(server._resident, server._carried))
    with compiling_for(target, mesh):
        formats, _ = serving_kernel.resident_formats(
            model, variables, server.pad_id, server.rows.placement, 1, shapes,
            serving_kernel.state_shardings(mesh, shapes), None, *rest)
        _, admitting = serving_kernel.decode_programs(formats, None, options.compiler_options())
        call = server.programs.admitting_calls({serving_kernel.AdmittedSize(1, serving_kernel.Piece(128)): [
            server.sizes.whole]})[0]
        compiled, _ = serving_kernel.settled_executable(admitting.executable, (
            model, variables, server.pad_id, call.placement, 1, *serving_kernel.split_donated(shapes),
            placed(call.admission), *rest))
    return compiled


def assert_reads_settled_weights(program, arguments) -> None:
    """`program`, a server's own, at `arguments`: its launches read their matrices ahead of their waits
    (`compiling.SETTLED`), none of them written by it first, and compiled unstated none does."""
    from dew.nn.kernels.templates import compiling

    def settled_launches(compiled) -> int:
        compiling.settled_reads(compiled)
        return sum(bool(dict(each.proto.frontend_attributes.map).get(compiling.SETTLED))
                   for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module)
                   if each.opcode == "custom-call")

    compiled, settled = serving_kernel.settled_executable(program.executable, arguments)
    assert settled and settled_launches(compiled) > 0
    unstated = (*arguments, False)
    assert settled_launches(program.executable(*unstated)) == 0


def test_a_servers_step_reads_its_weights_ahead_of_its_waits():
    """A server's decode step through its own compilation (`resident_formats`, then `decode_programs` with the
    layouts and donation it settles): its projections' launches read their matrices ahead of their waits (row
    17550)."""
    server = bf16_server(wide_decoder(), 2, capacity=64)
    mesh, _, placed = on_gpus("sm90")
    variables, resident, carried = map(placed, (server.variables, server._resident, server._carried))
    shapes = serving_kernel.joined(resident, carried)
    model, rows, rest = server.model, server.rows.placement, step_rest(server)
    with compiling_for("sm90", mesh):
        formats, _ = serving_kernel.resident_formats(
            model, variables, server.pad_id, rows, 1, shapes, serving_kernel.state_shardings(mesh, shapes),
            None, *rest)
        program, _ = serving_kernel.decode_programs(formats, None, options.compiler_options())
        assert_reads_settled_weights(
            program, (model, variables, server.pad_id, rows, 1, resident, carried, None, *rest))


def test_a_prefill_on_a_mesh_of_its_own_reads_its_weights_ahead_of_its_waits():
    """The prefill a server runs on a mesh of its own, compiled for an H100 as the server compiles it, at a
    width of one cluster: its projections' launches read their matrices ahead of their waits (row 17550)."""
    server = bf16_server(wide_decoder(), 2, capacity=256, prefill_mesh=MeshSpec().build(jax.devices()[:1]))
    mesh, _, placed = on_gpus("sm90")
    assert server.programs.apart is not None
    model, variables, pad_id, placement, slots, admission, progress, _ = server.programs.apart._arguments(
        server.model, server.pad_id, server.rows.placement, serving_kernel.Piece(64, 64),
        server.programs.blank(1, 64, ()), server.progress, None, shapes=True)
    with compiling_for("sm90", mesh), whole(), placing(FORWARD):
        assert_reads_settled_weights(serving_kernel.apart_program(), (
            model, placed(variables), pad_id, placement, slots, placed(admission), progress, None))


def _reads_its_table(compiled, rows_pages: tuple[int, int]) -> bool:
    """Whether a Rime launch of `compiled` takes the pool's table, XLA's S32 (`PrimitiveType` 4) of
    `rows_pages` (its rows and each row's pages), as an operand."""
    (module,) = hlo.compiled_modules(compiled)
    ops = list(hlo.instructions(module))
    shape = {(each.computation, each.name): (each.proto.shape.element_type, (*each.proto.shape.dimensions,))
             for each in ops}
    launches = [call for call in ops if call.custom_call_target == "__rime$kernel"]
    return any((4, rows_pages) in [shape[call.computation, at] for at in call.operands] for call in launches)


@pytest.mark.parametrize("target", ["sm90", "sm100", "sm103"])
def test_a_servers_mixed_admitting_step_over_short_pages_reads_the_pool_through_its_table(target):
    """A server's admitting step of a prompt piece beside its decoding rows (five rows, a span a query), over
    16-key pages, compiled for `target`: its attention reads the pool through its table, Rime's launch over
    each row's pages where they lie, none gathered out of the pool (row 19742's step)."""
    server = bf16_server(wide_decoder(vocab_size=1024, emb_features=1024, max_seq_len=1024), 4, capacity=1024,
                         admission=2, cache=PagedKV(page_size=16, prefix_cache=True))
    # The launch reading the pool through its table takes each row's pages, 1024 slots of 16 a row of five.
    assert _reads_its_table(admitting_compiled(server, target), (5, 1024 // 16)), target


def test_an_a100_servers_admitting_step_over_pages_shallower_than_a_two_consumer_tile_compiles():
    """A server of 32 heads of 64 over 64-key pages, its admitting step compiled for an A100: its attention
    compiles, Rime's launch reading the pool through its table, 1024 slots of 64 a row of two (a paged
    server's start raised pricing a key tile deeper than a page)."""
    decoder = wide_decoder(num_heads=32, num_kv_heads=32, head_dim=64, max_seq_len=1024)
    server = bf16_server(decoder, 1, capacity=1024, admission=1,
                         cache=PagedKV(page_size=64, pages=16, prefix_cache=False))
    assert _reads_its_table(admitting_compiled(server, "sm80"), (2, 1024 // 64))


@pytest.mark.parametrize("target", ["sm80", "sm90", "sm100"])
@pytest.mark.parametrize("heads, kv_heads", [(8, 2), (16, 4)])
def test_a_servers_admitting_step_of_narrow_heads_over_short_pages_reads_the_pool_through_its_table(
        target, heads, kv_heads):
    """A server of 64-wide heads, grouped over fewer key heads, over 16-key pages: its admitting step compiled
    for `target` reads the pool through its table, Rime's launch over each row's pages, 1024 slots of 16 a row
    of five (a Hopper's template copy of a 64-wide head's 16-row page raised its tile count)."""
    decoder = wide_decoder(num_heads=heads, num_kv_heads=kv_heads, head_dim=64, max_seq_len=1024)
    server = bf16_server(decoder, 4, capacity=1024, admission=1,
                         cache=PagedKV(page_size=16, prefix_cache=False))
    assert _reads_its_table(admitting_compiled(server, target), (5, 1024 // 16)), target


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
