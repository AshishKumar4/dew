"""A served request draws what the same request draws alone.

The server keeps a resident cache and moves rows in and out of it, so the
checks are that no row sees another row's state: a batch of mixed lengths
and budgets, a row admitted while others run, a slot reused after its row
left, a queue longer than the slots, and a request too large for the cache.
"""

import contextlib
import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import float64_held
from flax import linen as nn
from map_judge import marked_seeds
from model_support import Digits, allocated_cache, attending, decoder, initialized, serving_task as task
from reference_error import as_given, assert_as_exact, dew_path
from serving_support import (
    Served,
    admission_bytes,
    assert_same_draws,
    assert_same_generation,
    assert_served_as_exact,
    assert_served_through_its_cache_as_exact,
    assert_served_to_the_bit,
)
from sharded import assert_sharded

from dew.inference import RunProcessor, TextGeneration
from dew.inference.banks import HeldBanks
from dew.inference.loading import place
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.interop.decoder_parts import decoder_axes
from dew.mesh import BATCH_AXES
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.kv_cache import POOLED, KVCache, leaf_name
from dew.nn.sharding import boxed
from dew.sampling import Sampling, Speculative
from dew.training import Layout, MeshSpec

VOCAB = 13
EOS = 12
PROMPTS = ["12", "5", "1234567", "98", "321"]
BUDGETS = [5, 9, 3, 12, 7]
MESH_SEEDS = 16
"""The mesh server's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` (2026-10-21,
on armada: 16 for each of the three meshes)."""
INTERPRETED_BUDGETS = [2, 3, 1, 4, 2]
"""`PROMPTS`' budgets where an interpreted kernel runs each step's launches: a few tokens a request, each
ending at its own step."""


def workload(draw, budgets=BUDGETS) -> list:
    """`draw(prompt, budget, key=index)` of each of the workload's prompts (`PROMPTS`) at `budgets`: a lone
    call's draws, or a server's tickets where `draw` submits."""
    return [draw(prompt, budget, key=index)
            for index, (prompt, budget) in enumerate(zip(PROMPTS, budgets, strict=True))]


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("stack_scan", ["plain", "scanned"], indirect=True)
def test_a_server_over_split_rows_takes_its_projections_on_each_devices_rows(stack_scan):
    """A bf16 decoder served on a two-device mesh whose slots split its rows, its layers each its own or
    scanned as one stack, the GEMM template named and interpreted as an H100's: its projections take the
    template's launch on each device's own rows, each weight entering whole (`dew.nn.sharding.FORWARD`,
    traced under `placing`), as a trainer's step takes them per shard, and every request draws what it
    draws alone on one device: a served step traced under no placement left every product to the
    partitioner, which no launch takes."""
    from dew.nn.kernels import generation

    model = decoder().clone(dtype="bfloat16", emb_features=64, max_seq_len=128, num_layers=2)
    served = TextGeneration(model, initialized(model),
                            RunProcessor(Digits()), sampling=task().sampling)
    with boxed(decoder_axes(model)):
        placed = served.bind(place(served.variables, MeshSpec().build(jax.devices()[:2]),
                                   Layout(min_shard=1, tolerance=1.0)))
    with (generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as routes):
        _, tickets = served_alongside(placed, slots=2, admission=2, budgets=INTERPRETED_BUDGETS)
        alone = workload(served, INTERPRETED_BUDGETS)
    assert any(route.choice is generation.Choice.GROUPED_MATMUL and route.kernel == "mosaic"
               for route in routes), routes
    for ticket, lone in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), lone)


@pytest.mark.mesh(devices=3)
def test_a_server_decoding_on_one_device_prefills_its_split_rows_through_each_devices_launch():
    """A bf16 decoder decoding on one device with no mesh, its prompts prefilled on two devices of their own
    whose rows split, the GEMM template named and interpreted as an H100's: the prefill's projections take
    the template's launch on each prefilling device's rows, each weight whole (`dew.nn.sharding.FORWARD`,
    which the prefill takes on its mesh whether or not the decode has one), and every request draws what
    it draws alone: an unmeshed server traced its prefill under no placement, whose chosen launch the
    partitioned rows refused."""
    from dew.nn.kernels import generation

    model = decoder().clone(dtype="bfloat16", emb_features=64, max_seq_len=128)
    served = TextGeneration(model, initialized(model),
                            RunProcessor(Digits()), sampling=task().sampling)
    placed = dataclasses.replace(served, variables=jax.device_put(served.variables, jax.devices()[0]))
    prefilling = MeshSpec().build(jax.devices()[1:3])
    # Prompts two at a time, each admission's rows split one a prefilling device: a lone row's admission
    # splits over none, which no launch takes whole on that mesh and the chosen kernel would refuse.
    requests = list(zip(PROMPTS[:4], INTERPRETED_BUDGETS[:4], strict=True))
    with (generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic")):
        server = Server.from_task(placed, slots=4, capacity=128, admission=2, prefill_mesh=prefilling)
        tickets = [server.submit(prompt, budget, key=index)
                   for index, (prompt, budget) in enumerate(requests)]
        server.run()
        alone = [served(prompt, budget, key=index) for index, (prompt, budget) in enumerate(requests)]
    for ticket, lone in zip(tickets, alone, strict=True):
        assert_same_draws(ticket.result(), lone)



def test_a_servers_programs_are_kept_by_their_admissions_trees():
    """A server keeps a prefill's and a step's programs by their admission as the program reads it: two
    admissions whose leaves are shaped alike, one carrying a prompt's image groups and the other its block
    groups, or alike but in a leaf's dtype, each run their own (row 19396: kept by the leaves' shapes alone,
    the second ran the first's executable, which takes the first's tree)."""
    from dew.inference.serving_kernel import Dispatched
    from dew.nn.kernels.options import program

    def weighed(weight, admission, settled=False):
        del settled
        scale = 2 if "image_groups" in admission else 3
        return weight * scale + sum(jnp.sum(leaf) for leaf in jax.tree.leaves(admission))

    dispatched = Dispatched(program(weighed, static_argnums=(2,)), varying=(1,))
    tokens, weight = jnp.ones((2, 4), jnp.int32), jnp.float32(10)
    for name, scale in (("image_groups", 2), ("block_groups", 3)):
        for held in (tokens, tokens.astype(jnp.int16), tokens + 1):
            admission = {"tokens": held, name: jnp.zeros((2, 4), jnp.int32)}
            assert float(dispatched(weight, admission)) == 10 * scale + int(jnp.sum(held))

PACKED_SEEDS = {"kv_shared": 8, "k_eq_v": 8, "output_gate": 8, "gated_streams": 8, "qkvz": 8}
"""Each case's declared draws of the packed layout against the plain one (check 1), sized by `seeds_for` on
an EPYC 7713 (x86-64-v3, the level that needs most) and a 9684X, the decoder's heads 16 wide."""


@attending("reference")
@pytest.mark.parametrize("case", PACKED_SEEDS)
def test_inference_projection_layout_preserves_special_attention_logits(case):
    """The inference layout of a decoder's projections (`inference_projections`, its projections packed)
    over a decoder that shares its last layer's keys and values, reads its values from its keys, or gates
    its attention's output: every logit on par with the plain layout's from the plain model in float64
    (check 1, two layouts of one model's weights), the logits whole and each a leaf of its own, over drawn
    weights and tokens."""
    from model_support import float64_twin

    from dew.nn.projections import inference_projections, projection_groups, unpacked

    model = CausalTransformer(
        vocab_size=VOCAB, emb_features=32, num_layers=2, num_heads=2, num_kv_heads=1, head_dim=16,
        mlp_features=64, max_seq_len=64,
        kv_shared_layers=(1,) if case == "kv_shared" else None, attention_k_eq_v=case == "k_eq_v",
        v_norm=case == "k_eq_v", output_gate=case == "output_gate")
    if case in ("gated_streams", "qkvz"):
        from dew.nn.engram import Engram
        from dew.nn.hyper_connections import HyperConnections
        from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer

        mixer = GatedDeltaNetMixer(linear_num_key_heads=2, linear_num_value_heads=4,
                                   linear_key_head_dim=8, linear_value_head_dim=8,
                                   linear_conv_kernel_dim=4, fused_in_proj=case == "qkvz")
        lookup = Engram(layer_ids=(0,), num_embeddings=(), max_ngram_size=2, vocab_size=32,
                        n_heads=2, head_dim=8, compressed_vocab_size=32, ple_conv_kernel_size=2)
        model = model.clone(vocab_size=32, dtype=jnp.bfloat16, mixer=mixer, pre_norms=False,
                            hyper_connections=HyperConnections(hc_mult=4, head="gated", hc_lowrank=16),
                            engram=lookup, final_norm=False)
    init = jax.jit(lambda key, tokens: nn.unbox(model.init(key, tokens)))

    def draw(seed):
        """A seed's weights, their inference layout, packed once as a server packs them, and tokens."""
        tokens = jax.random.randint(jax.random.fold_in(jax.random.key(5), seed), (2, 8), 0, VOCAB)
        variables = init(jax.random.fold_in(jax.random.key(13), seed), tokens)
        return variables, inference_projections(model, variables), tokens

    def logits(module, variables, tokens):
        """The logits, whole and each logit a leaf of its own, so no other logit's rounding error buys
        budget for one wrong logit's."""
        out = module.apply(variables, tokens)
        return {"logits": out, "each": tuple(out.reshape(-1))}

    if case in ("gated_streams", "qkvz"):
        original, packed, _ = draw(0)
        groups = projection_groups(model, original)
        assert {"down_inject_proj", "in_proj_all", "kv_proj"} <= {group.packed for group in groups}
        restored = unpacked(model, packed)
        assert jax.tree.structure(restored) == jax.tree.structure(original)
        for before, after in zip(jax.tree.leaves(original), jax.tree.leaves(restored), strict=True):
            np.testing.assert_array_equal(before, after)
    wide = float64_twin(model)
    assert_as_exact(lambda variables, packed, tokens: logits(model, packed, tokens),
                    dew_path(lambda variables, packed, tokens: logits(model, variables, tokens)), draw,
                    f"{case} packed projections", seeds=PACKED_SEEDS[case],
                    truth_fn=lambda variables, packed, tokens: logits(wide, variables, tokens))


@pytest.mark.parametrize("dtype", ["int8", "fp8"])
def test_quantized_weights_serve_the_same_greedy_text_as_the_task(dtype):
    from dew.quantization import Quantization

    pytest.importorskip("qwix")
    bound = task().quantized(Quantization(dtype=dtype, weight_only=True))
    server = Server.from_task(bound, slots=2, capacity=128)
    prompts = ["12", "567"]
    served = server(prompts, 4, key=3)
    alone = [bound(prompt, 4, key=3) for prompt in prompts]
    assert [result.text for result in served] == [result.text for result in alone]
    for result, expected in zip(served, alone, strict=True):
        assert_same_draws(result, expected)


def test_a_server_holds_rows_past_the_cache_its_model_opens_by_default_within_its_stated_context():
    """A decoder whose default cache (`max_seq_len`, 64 slots) a loader opens below the context its checkpoint
    states (`context_length`, 256): a server's rows of 128 slots hold within that context
    (`protocols.cache_ceiling`), each served row the task's own draw."""
    base = task(capacity=64)
    bound = TextGeneration(base.model.clone(context_length=256), base.variables, RunProcessor(Digits()),
                           sampling=base.sampling)
    server = Server.from_task(bound, slots=2, capacity=128)
    prompts = ["12", "567"]
    for result, prompt in zip(server(prompts, 4, key=3), prompts, strict=True):
        assert_same_draws(result, bound(prompt, 4, key=3))


@pytest.mark.parametrize("options", [{}, {"cache": PagedKV(page_size=16, pages=12)}],
                         ids=["dense", "paged"])
def test_a_multimodal_model_serves_over_its_language_models_cache(options):
    """A wrapper that conditions its language model on images, as Qwen3.5 and Gemma 3 load,
    holds its cache in that language model, whose layout a server replaces through the wrapper
    (`Layered.with_kv_cache`), dense or paged: every served row of a text prompt is the greedy
    continuation a fresh full forward gives at each token, and the lone task call's."""
    from model_support import greedy_walk
    from tiny_models import build_model, tiny_inputs

    model = build_model("multimodal_transformer", dtype="float32").with_cache_capacity(128)
    args, fields = tiny_inputs("multimodal_transformer", jax.random.key(0))
    params = initialized(model, *args, key=1, **fields)
    bound = TextGeneration(model, params, RunProcessor(Digits()), sampling=Sampling(temperature=0))
    alone = workload(bound)
    _, tickets = served_alongside(bound, **options)
    for ticket, lone, prompt, budget in zip(tickets, [*alone, alone[2]], [*PROMPTS, PROMPTS[2]],
                                            [*BUDGETS, BUDGETS[2]], strict=True):
        served = ticket.result()
        assert_same_draws(served, lone)
        ids = np.asarray([Digits().encode(prompt)], np.int32)
        # A generation's tokens are the prompt and its continuation.
        walked = greedy_walk(model, params, ids, budget)
        np.testing.assert_array_equal(served.host().tokens[:, :walked.shape[1]], walked)


DELTA_NET = {"linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 6,
             "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}
"""`hybrid_model`'s gated delta net's fields."""

THIN_DELTA_NET = {"linear_num_key_heads": 1, "linear_num_value_heads": 1, "linear_key_head_dim": 4,
                  "linear_value_head_dim": 4, "linear_conv_kernel_dim": 2}
"""A delta net of one 4-by-4 value head and a two-tap convolution: a row state of 224 bytes, under half
a page of four tokens' keys (512 bytes, beside their values' bounds), so a host tier holds more states than
pages."""


def _settled_launches(compiled) -> int:
    """The launches of `compiled` that read a matrix ahead of their waits (`compiling.SETTLED`), none of them
    written by it first (`compiling.settled_reads`)."""
    from dew.nn.kernels.templates import compiling
    from dew.telemetry import hlo

    compiling.settled_reads(compiled)
    (module,) = hlo.compiled_modules(compiled)
    return sum(bool(dict(each.frontend_attributes.map).get(compiling.SETTLED))
               for computation in hlo.walk(module).computations for each in computation.instructions
               if each.opcode == "custom-call")


@pytest.mark.parametrize(("target", "slots"), [("sm90", 2), ("sm103", 1), ("sm100", 1)])
def test_a_servers_step_reads_weights_in_its_resident_layout(target, slots):
    """A server's decode step through the real serving compilation
    path (`resident_formats` -> `decode_programs` with real layouts/donation -> `settled_executable`, rows
    17550, 17779): its projections' launches read their matrices ahead of their waits (`compiling.SETTLED`),
    the compiled step writes none of them first (`compiling.settled_reads`), and compiling the same program
    unstated emits zero settled reads. On a single decode row the reduction takes the
    weights in their depth-contiguous layout without transposing a matrix."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.batch import unboxed
    from dew.inference import serving_kernel
    from dew.nn.kernels import generation
    from dew.nn.kernels.options import compiler_options

    model = CausalTransformer(vocab_size=128, emb_features=2048, num_layers=1, num_heads=16, num_kv_heads=4,
                              head_dim=128, mlp_features=2048, max_seq_len=256, dtype="bfloat16")
    # Its weights held in the dtype its projections read, each read as it is held.
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16),
                          jax.jit(model.init)(jax.random.key(0), jnp.ones((1, 4), jnp.int32)))
    server = Server.from_task(TextGeneration(model, params, sampling=Sampling(temperature=0)), slots=slots,
                              capacity=64)
    mesh = Mesh(np.array(generation.compile_only_gpus(target)), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())

    def placed(tree):
        return jax.tree.map(
            lambda leaf: None if leaf is None else jax.ShapeDtypeStruct(leaf.shape, leaf.dtype,
                                                                        sharding=on_gpu),
            tree, is_leaf=lambda leaf: leaf is None)

    variables = placed(server.variables)
    resident, carried = placed(server._resident), placed(server._carried)
    shapes = serving_kernel.joined(resident, carried)
    shardings = serving_kernel.state_shardings(mesh, shapes)
    arguments = (server.model, variables, server.pad_id, server.rows.placement, 1, resident, carried, None,
                 server.transforms, server.stopping, server.grammar, server.progress, server.sampling.head)

    with compiling_for(target, mesh):
        weights = serving_kernel.parameter_formats(variables, slots)
        formats, _ = serving_kernel.resident_formats(
            server.model, variables, server.pad_id, server.rows.placement, 1, shapes, shardings, None,
            server.transforms, server.stopping, server.grammar, server.progress, server.sampling.head,
            weights=weights)
        decode_program, _ = serving_kernel.decode_programs(formats, None, compiler_options(), weights=weights)
        compiled, settled = serving_kernel.settled_executable(
            decode_program.executable, arguments, contiguous=serving_kernel.contiguous_paths(weights))
        if slots == 1:
            inputs = unboxed(compiled.input_formats[0][0])
            kernels = [fmt for path, fmt in jax.tree_util.tree_leaves_with_path(inputs)
                       if leaf_name(path) == "kernel"]
            assert kernels and all(fmt.layout.major_to_minor == (1, 0) for fmt in kernels)
            # Even one transpose of a dense kernel would fill this workspace.
            assert compiled.memory_analysis().temp_size_in_bytes < model.emb_features ** 2 * 2
            return
        unstated_args = (*arguments, False)
        unstated = decode_program.executable(*unstated_args)

    assert settled is True
    assert _settled_launches(compiled) > 0
    assert _settled_launches(unstated) == 0


def test_a_prefill_on_a_mesh_of_its_own_reads_its_weights_ahead_of_its_waits():
    """The prefill a server runs on a mesh of its own (`Server.from_task`'s `prefill_mesh`), compiled for an
    H100 as the server compiles it (`serving_apart.PrefillMesh`) at a single-CTA prefill bucket (64 tokens,
    where `sm90` derives `cluster=1` so `mosaic_gpu._plain` admits settled reads): its projections' launches
    read their matrices ahead of their waits through the algebra rewrite (`compiling.SETTLED`), while
    compiling the same program unstated emits zero settled launches (row 17550)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.inference import serving_kernel
    from dew.nn.kernels import generation
    from dew.nn.sharding import FORWARD, placing, whole

    model = CausalTransformer(vocab_size=128, emb_features=2048, num_layers=1, num_heads=16, num_kv_heads=4,
                              head_dim=128, mlp_features=2048, max_seq_len=256, dtype="bfloat16")
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), initialized(model))
    server = Server.from_task(TextGeneration(model, params, sampling=GREEDY), slots=2, capacity=256,
                              prefill_mesh=MeshSpec().build(jax.devices()[:1]))
    mesh = Mesh(np.array(generation.compile_only_gpus("sm90")), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())
    assert server._apart is not None
    model, variables, pad_id, placement, slots, admission, progress, _ = server._apart._arguments(
        server.model, server.pad_id, server.rows.placement, serving_kernel.Piece(64, 64),
        server._blank(1, 64, ()), server.progress, None, shapes=True)
    variables, admission = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=on_gpu), (variables, admission))
    arguments = (model, variables, pad_id, placement, slots, admission, progress, None)
    program = serving_kernel.apart_program()
    with compiling_for("sm90", mesh), whole(), placing(FORWARD):
        compiled, settled = serving_kernel.settled_executable(program.executable, arguments)
        unstated_args = (*arguments, False)
        unstated = program.executable(*unstated_args)
    assert settled is True
    assert _settled_launches(compiled) > 0
    assert _settled_launches(unstated) == 0


@pytest.mark.parametrize("dtype, cache", [("bfloat16", DenseKV()), ("float32", DenseKV()),
                                          ("float32", PagedKV(page_size=16, pages=4)),
                                          ("bfloat16", PagedKV(page_size=16, pages=4))],
                         ids=["bf16", "fp32", "fp32, paged", "bf16, paged"])
def test_a_servers_step_keeps_no_leaf_no_step_reads_and_norms_its_heads_in_one_launch(dtype, cache):
    """A one-row server's decode step compiled for a B300: its next token's logits read every leaf the
    server's cache holds, so no step writes one for nothing (a bf16 step wrote its values' bound, a reduction
    and a write a layer, which only the template's paged decode would choose its walk by, and its fast form
    walks plainly; an fp32 paged step kept one too, though the template takes no fp32 pages), and normed
    query and key heads cost it no more than one launch a layer over a decoder without them. A bf16 paged
    step takes the template, named here."""
    from jax.sharding import Mesh
    from kernel_compile import compiling_for

    from dew.nn.kernels import generation
    from dew.telemetry import hlo

    layers = 2
    mesh = Mesh(np.array(generation.compile_only_gpus("sm103")), ("data",))

    def compiled(qk_norm):
        model = CausalTransformer(vocab_size=128, emb_features=256, num_layers=layers, num_heads=4,
                                  head_dim=64, mlp_features=512, max_seq_len=64, dtype=dtype, qk_norm=qk_norm)
        params = jax.tree.map(lambda leaf: leaf.astype(dtype), initialized(model))
        served = Server.from_task(TextGeneration(model, params, sampling=GREEDY), slots=1, capacity=64,
                                  cache=cache).model

        def logits(params, cache, ids):
            return served.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])[0]

        paged = {"paged_decode": "template"} if isinstance(cache, PagedKV) and dtype == "bfloat16" else {}
        with compiling_for("sm103", mesh), generation.chosen(**paged):
            held = jax.eval_shape(lambda params: allocated_cache(served, params, 1), params)
            arguments = (jax.eval_shape(lambda params: params, params), held,
                         jax.ShapeDtypeStruct((1, 1), jnp.int32))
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


@pytest.mark.parametrize("boxes", [False, True], ids=["arrays", "a draw's boxes"])
def test_a_server_over_weights_its_caller_keeps_reads_their_projections_packed(boxes):
    """A server of weights a caller keeps on the devices, a layer at a time, holds every projection group its
    model reads packed (`projections.packed_beside`), from its start and through a reload, beside the
    caller's arrays, none given up: its every step read each group's members apart, a launch each, where a
    load's store and a scanned one were packed. A draw's own tree, its leaves boxed with their axes' names,
    is held so too. It draws the tokens a task draws over the same weights, and the reloaded server the same
    bits."""
    from dew.nn.projections import pending, projection_groups

    model = measured_decoder()
    params = jax.jit(model.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    bound = TextGeneration(model, params if boxes else nn.unbox(params), sampling=GREEDY)
    kept = jax.tree.leaves(bound.variables)
    assert projection_groups(bound.model, bound.variables)
    server, prompts, drawn = Server.from_task(bound, slots=2, capacity=64), ([5, 6, 7], [9, 8]), []
    for _ in range(2):
        assert not pending(bound.model, server.variables)
        tickets = [server.submit(prompt, 6, key=0) for prompt in prompts]
        server.run()
        drawn.append([ticket.result() for ticket in tickets])
        server.reload(bound.variables)
    for prompt, first, again in zip(prompts, *drawn, strict=True):
        np.testing.assert_array_equal(first.host().tokens, bound([prompt], 6, key=0).host().tokens)
        assert_same_generation(again, first)
    assert not any(leaf.is_deleted() for leaf in kept)


def test_a_one_row_servers_prompt_rows_read_its_depth_contiguous_weights_where_they_lie():
    """A one-row server lays its dense kernels and expert banks depth-contiguous (`parameter_formats`), and
    its mixed step multiplies a prompt's rows by the same weights. Each product reads its matrix as it lies:
    the decode row reduces a laid kernel along the contiguous depth (XLA) while a row-major kernel beside it
    keeps its vector, a prompt's rows take the launches a row-major weight's would, and no kernel or bank
    is transposed for either (sm103, compile-only)."""
    import re

    from flax import linen as nn
    from jax.experimental.layout import Format, Layout
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew import _cache
    from dew.nn import moe
    from dew.nn.dense import Dense
    from dew.nn.kernels import generation

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103")), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())
    width, hidden, experts, slots = 1024, 256, 16, 4
    names = ("gate_proj", "up_proj", "down_proj")
    mixture = moe.ExpertMLP(experts, hidden, width, dtype=jnp.bfloat16)

    class Projected(nn.Module):
        @nn.compact
        def __call__(self, x):
            laid = Dense(width, use_bias=False, dtype=jnp.bfloat16, name="laid_proj")(x)
            return Dense(width, use_bias=False, dtype=jnp.bfloat16, name="row_proj")(laid)

    def spec(shape, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=on_gpu)

    kernel = spec((width, width))
    banks = (spec((experts, width, hidden)), spec((experts, width, hidden)), spec((experts, hidden, width)))
    weights = {f"bf16[{','.join(map(str, leaf.shape))}]" for leaf in (kernel, *banks)}

    def step(x, kernel, row, banks, routing, ids):
        y = Projected().apply({"params": {"laid_proj": {"kernel": kernel}, "row_proj": {"kernel": row}}}, x)
        held = {name: {"kernel": bank} for name, bank in zip(names, banks, strict=True)}
        return mixture.apply({"params": held}, y, routing, ids)

    def compiled(rows: int, laid: bool):
        placed = ((Format(Layout((1, 0)), on_gpu), on_gpu,
                   tuple(Format(Layout((0, 2, 1)), on_gpu) for _ in banks))
                  if laid else (on_gpu, on_gpu, (on_gpu,) * len(banks)))
        contiguous = frozenset({("params", "laid_proj", "kernel"),
                                *(("params", name, "kernel") for name in names)})
        arguments = (spec((rows, width)), kernel, kernel, banks, spec((rows, slots), jnp.float32),
                     spec((rows, slots), jnp.int32))
        with (compiling_for("sm103", mesh), moe.inference_exchanges(),
              _cache.DEPTH_CONTIGUOUS(new_value=contiguous if laid else frozenset()),
              generation.routes() as routes):
            lowered = jax.jit(step, in_shardings=(on_gpu, *placed, on_gpu, on_gpu)).lower(*arguments)
            executable = lowered.compile()
        text = executable.as_text()
        # A weight-sized array the step writes is a copy of a weight in another layout.
        written = [line for line in text[text.find("ENTRY"):].splitlines()
                   if re.search(r"= (bf16\[[\d,]+\])\{[\d,]+\} (fusion|copy|transpose)\(", line)
                   and re.search(r"= (bf16\[[\d,]+\])", line)[1] in weights]
        chosen = sorted((route.choice.value, route.kernel) for route in routes
                        if route.choice is generation.Choice.GROUPED_MATMUL)
        return written, chosen

    decoded, decoded_routes = compiled(1, laid=True)
    assert not decoded and {("grouped_matmul", "xla"), ("grouped_matmul", "vector")} <= set(decoded_routes)
    prompt, prompt_routes = compiled(256, laid=True)
    assert not prompt, prompt
    assert prompt_routes == compiled(256, laid=False)[1]


def test_a_named_product_of_several_projections_keeps_the_storage_it_reads():
    """A one-row server's storage order never overrides a named route: where a product of several
    projections at once is named (a fused MLP, side-by-side projections, joined gates), the server keeps
    their kernels as that product reads them, and a named fused MLP's prompt rows run fused; unnamed, the
    same kernels lie depth-contiguous (`parameter_formats`; sm103, compile-only)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew import _cache
    from dew.inference import serving_kernel
    from dew.nn import moe
    from dew.nn.kernels import generation
    from dew.nn.mlp import GatedMLP

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103")), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())
    width, hidden = 1024, 2048
    mlp = GatedMLP(hidden_features=hidden, out_features=width, activation="swiglu", dtype=jnp.bfloat16)
    shapes = {"gate_proj": (width, hidden), "up_proj": (width, hidden), "down_proj": (hidden, width)}
    params = {"params": {name: {"kernel": jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=on_gpu)}
                         for name, shape in shapes.items()}}

    def served(**chosen):
        with compiling_for("sm103", mesh), generation.chosen(**chosen):
            contiguous = serving_kernel.contiguous_paths(serving_kernel.parameter_formats(params, 1))
            with (moe.inference_exchanges(), _cache.DEPTH_CONTIGUOUS(new_value=contiguous),
                  generation.routes() as routes):
                jax.jit(mlp.apply).lower(params, jax.ShapeDtypeStruct((256, width), jnp.bfloat16,
                                                                      sharding=on_gpu))
        return contiguous, {route.kernel for route in routes if route.choice is generation.Choice.GATED_MLP}

    assert served()[0] == {("params", name, "kernel") for name in shapes}
    for choice in ("gate_up", "qkv", "delta_gates"):
        assert not served(**{choice: "joined"})[0], choice
    assert served(gated_mlp="fused") == (frozenset(), {"fused"})


def hybrid_model(vocab_size: int = VOCAB, width: int = 16, delta_net: dict = DELTA_NET) -> CausalTransformer:
    """Qwen3.5's stack at toy size: two gated-delta-net layers (`delta_net`'s fields), whose recurrent
    memory and conv tail are each row's own state, and one full-attention layer, whose keys a paged server
    pages."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=3, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=2 * width, max_seq_len=128, dtype="float32",
        layer_types=("linear_attention",) * 2 + ("full_attention",),
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": delta_net}}})


def parallel_hybrid_model(vocab_size: int = VOCAB, width: int = 16) -> CausalTransformer:
    """Falcon-H1's stack at toy size: every layer Mamba-2 beside attention on one norm
    (`dew.nn.mixers.parallel`), each branch scaled in and out, the Mamba-2 branch's state and conv tail
    each row's own and the attention branch's keys a paged server's pages."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=2, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=2 * width, max_seq_len=128, dtype="float32",
        mixer={"class": "parallel", "fields": {"branches": [
            {"name": "mamba", "input_multiplier": 1.3, "output_multiplier": 0.7,
             "mixer": {"class": "mamba2", "fields": {"num_heads": 4, "head_dim": 8, "state_size": 8,
                                                     "n_groups": 1, "chunk_size": 4}}},
            {"name": "attention", "input_multiplier": 0.8, "output_multiplier": 0.6,
             "mixer": {"class": "attention", "fields": {}}}]}})


def hybrid_task(stack=hybrid_model):
    """A hybrid `stack`'s greedy task (`hybrid_model`'s by default), over drawn weights."""
    model = stack()
    params = initialized(model)
    return TextGeneration(model, params, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=EOS))


HYBRID_CACHE = PagedKV(page_size=4, pages=40, prefix_cache=True)
"""Full pages of 4 prompt tokens shared, a row's recurrent state kept beside them."""
HYBRID_SHARED = {"slots": 2, "capacity": 64, "cache": HYBRID_CACHE}
"""A paged server sharing full pages of 4 prompt tokens, its rows' recurrent state beside them."""


@dataclasses.dataclass(frozen=True)
class HybridSite:
    """A shared prefix site's model and draws: its declared seeds, sized paired by `seeds_for` on armada,
    its vocabulary and width, and the tokens each request draws. A site sized each run drew twice its
    count again as pilots, two thirds of its draws (evicted's 141 s, armada)."""

    seeds: int
    vocab: int = 256
    width: int = 16
    budget: int = 8


WIDE_HYBRID = HybridSite(vocab=512, width=64, budget=16, seeds=256)
"""The site of the requests whose repeats share the most: at 256 words, 16 wide and 8 draws, fp32 sums as
users' are (ledger 1698) leave their scores' paired ratio unresolved within 512 seeds, which 512 words, 64
wide and 16 draws a request resolve at 256 (armada, rows/1698-serving-hybrid)."""
NARROW_HYBRID, NARROW_HYBRID_TAILED = HybridSite(seeds=256), HybridSite(seeds=512)
"""The sites at 256 words, 16 wide and 8 draws, sized paired by `seeds_for` on armada (11-03, at
0fccb01d79): every-page's and restores-past-admission's resolve at 256, one-entry-booked-twice's at 512,
as evicted's did, which the every-page site's server now holds to the bit."""


EVERY_PAGE = {"cache": dataclasses.replace(HYBRID_CACHE, prefix_state_every=1)}
"""A state kept at every page of a shared prefix."""
FROM_THE_HOST = {"slots": 1, "cache": PagedKV(page_size=4, pages=6, prefix_cache=True, prefix_states=4,
                                                host_pages=8)}
"""One slot over a pool of six pages with a host tier of eight and a store of four states."""


@attending("reference")
@pytest.mark.parametrize("requests, options, hits, rounds, site", [
    ((Served(12), Served(12), Served(12, flipped=(9,)), Served(12, flipped=(1,)), Served(12),
      Served(12, flipped=(6,))), {}, (0, 8, 16, 16, 24, 24), None, WIDE_HYBRID),
    ((Served(12), Served(12), Served(12, flipped=(9,))), {"chunk": 3}, (0, 8, 16), None, WIDE_HYBRID),
    ((Served(12), Served(12, flipped=(6,))), EVERY_PAGE, (0, 4), None, NARROW_HYBRID),
    ((Served(12), Served(12), Served(12)), {"admission": 1}, (0, 16), (1, 2), NARROW_HYBRID),
    ((Served(12), Served(12, flipped=(0,)), Served(12)), FROM_THE_HOST, (0, 0, 8), None, NARROW_HYBRID)],
    ids=["by-default", "in-pieces", "every-page", "restores-past-admission", "from-the-host"])
# Each map task draws every case's seeds it holds and pays its setup and compiles once: a larger task
# spreads them over more seeds.
@pytest.mark.check1_shards(seeds=256, per_task=64)
def test_a_hybrid_stack_reads_a_shared_prefix_with_the_state_its_prompt_left(requests, options, hits, rounds,
                                                                             site):
    """`assert_reads_a_shared_prefix`'s sites of 256 seeds, which CI draws in map tasks of 64."""
    assert_reads_a_shared_prefix(requests, options, hits, rounds, site)


@pytest.mark.parametrize("requests, options, hits, sized, draws", [
    ((Served(12), Served(12, flipped=(1,)), Served(12)),
     {"cache": dataclasses.replace(HYBRID_CACHE, prefix_states=1)}, (0, 0, 0), EVERY_PAGE, 512),
    ((Served(9), Served(12, flipped=(0,)), Served(12, flipped=(0, 1)), Served(9)),
     {"slots": 1, "admission": 1,
      "cache": PagedKV(page_size=4, pages=8, prefix_cache=True, prefix_states=4, host_pages=1)},
     (0, 0, 0, 0), FROM_THE_HOST, 256),
    ((Served(9), Served(9, flipped=(0,)), Served(9)),
     {"slots": 1, "admission": 1,
      "cache": PagedKV(page_size=4, pages=8, prefix_cache=True, prefix_states=1, host_pages=6)},
     (0, 0, 8), FROM_THE_HOST, 256)],
    ids=["evicted", "from-one-host-slot", "a-state-from-the-host"])
def test_a_hybrid_stack_keeps_or_loses_a_prefixs_state_to_the_bit_of_a_sized_sites_server(
        requests, options, hits, sized, draws):
    """What a server keeps of a shared prefix changes none of a row's bits. A store of one entry evicts the
    first prompt's state for the next one's, so its repeat reads nothing and computes its row again; a tier
    of one host slot keeps one of a prompt's two reclaimed pages, where the store holds the state after the
    deepest page only, so the repeat reads nothing back; a store of one entry sends a prompt's state to
    the host tier when another prompt's takes the entry, and its repeat reads it back with its pages. Each
    serves, over the draws its own sized site drew (`draws`), what the sized site's server of the same
    step serves the same requests (`sized`: `assert_reads_a_shared_prefix`'s every-page and from-the-host
    sites), every field to the bit, with its own shared prefix tokens (`hits`): that site's check 1
    holds its likelihoods.

    The bits agree by the engine's construction, under two conditions these sites meet. Wherever the store
    has an entry to keep a state in, a prompt's prefill is cut at its deepest shareable page, so a row that
    finds no state runs the same first piece that made the state another row restores, and the rest from
    the same bits. And the piece computed again runs among as many rows as the first did: every site here
    seats one request a round, where a GPU's products choose their algorithm by their row count, so a
    site that computes a row again inside a fuller step is no site of this kind."""
    site = NARROW_HYBRID
    model = hybrid_model(vocab_size=site.vocab, width=site.width)
    task = TextGeneration(model, initialized(model),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    assert_served_to_the_bit(task, requests, f"hybrid shared prefix {hits}",
                             serving={**HYBRID_SHARED, **options}, sized={**HYBRID_SHARED, **sized},
                             hits=hits, draws=draws, budget=site.budget)


def assert_reads_a_shared_prefix(requests, options, hits, rounds, site):
    """A shared prefix's pages hold its keys, and a hybrid stack's rows keep their recurrent memory and
    conv tail beside them: the server keeps the state a prompt leaves at its deepest shareable page
    boundary (and every `prefix_state_every` pages below it), a piece cut to end there, and a later prompt
    reuses the pages as deep as a state is kept, starting its row from that state. By default (a store of
    two entries): a repeat reads both full pages, as does a prompt agreeing with it past its deepest
    boundary; one agreeing nowhere reads none, its state taking the other entry, so the first prompt's
    is still kept and its repeat reads its pages again; one agreeing only through its first page reads
    none, as no state is kept there. Where a state is kept every page, that one reads its first page. Two
    prompts admitted together into a store of one entry keep one state, the later booking's, which the
    next round's repeat of it reads; two repeats seated together each restore their state, past the
    one prompt piece a call admits. A pool of six pages with a host tier spills the first prompt's pages
    while another prompt runs, its state kept in a store of four entries, and its repeat reads its pages
    back (a pool without the tier reads none: its other prompt takes the pages; `dew.inference.pages.States`).
    A store's or a tier's other fates of a state (evicted, half its pages kept, sent to the host) are
    `test_a_hybrid_stack_keeps_or_loses_a_prefixs_state_to_the_bit_of_a_sized_sites_server`'s. Each
    request draws what it draws alone and scores it as a full forward does (check 1)."""
    # A vocabulary of 256 at least and eight draws a request, so each request's scores spread enough to
    # measure: at 64, fp32 sums as users' are (ledger 2468) leave the ratio unresolved within 512 seeds.
    model = hybrid_model(vocab_size=site.vocab, width=site.width)
    task = TextGeneration(model, initialized(model),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    assert_served_as_exact(task, requests, f"hybrid shared prefix {hits}",
                           serving={**HYBRID_SHARED, **options}, hits=hits, rounds=rounds, budget=site.budget,
                           seeds=(site.seeds, site.seeds))


@attending("reference")
@pytest.mark.check1_shards(seeds=256, per_task=64)
def test_a_host_tier_of_more_states_than_pages_reads_each_state_back():
    """A hybrid stack whose row state is smaller than a page keeps more states on the host than pages
    (`THIN_DELTA_NET`: five states in two pages' bytes, a page's keys, values and their bounds), each in
    its own slot: three prompts send
    their states there as a store of one entry gives way, the third to the slot past the pages' count,
    and their repeats read each back with its own prefix (ledger 4602's review), each request drawing
    what it draws alone and scoring it as a full forward does (check 1)."""
    model = hybrid_model(256, delta_net=THIN_DELTA_NET)
    # It draws greedily to its budget alone, no end token, as the check scores every draw.
    task = TextGeneration(model, initialized(model),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    requests = (Served(9), Served(9, flipped=(0,)), Served(9, flipped=(0, 1)), Served(9, flipped=(0, 2)),
                Served(9, flipped=(0, 1)), Served(9, flipped=(0,)))
    serving = {**HYBRID_SHARED, "slots": 1, "admission": 1,
               "cache": PagedKV(page_size=4, pages=8, prefix_cache=True, prefix_states=1, host_pages=2)}
    server = Server.from_task(task, **serving)
    # More states than pages, whatever count the tier derives for them (its budget's own test above).
    assert server.rows.pages[0].states.host.slots > serving["cache"].host_pages
    assert_served_as_exact(task, requests, "thin hybrid host states", serving=serving,
                           rounds=(1,) * len(requests), budget=8, seeds=(256, 256))


def served_alongside(bound, slots=4, admission=2, budgets=BUDGETS, **options):
    """Every prompt submitted at once, plus the longest again once it is done,
    through a server with `options`; returns the server and the tickets."""
    return served_by(Server.from_task(bound, slots=slots, capacity=128, admission=admission, **options),
                     budgets)


def served_by(server, budgets=BUDGETS):
    """`served_alongside`'s requests, `PROMPTS` at `budgets`, through `server`; returns the server and the
    tickets."""
    tickets = workload(server.submit, budgets)
    server.run()
    tickets.append(server.submit(PROMPTS[2], budgets[2], key=2))
    server.run()
    return server, tickets


def shared_page(options: dict) -> int:
    """The prompt tokens a repeated "1234567" reads from its first run's pages under `options`: one full
    page of four where the server pages its cache in fours and shares prefixes, as a paged server does
    unless told not to (`prefix_cache` None), its last token prefilled again; none in pages of 16, which
    the prompt fills none of, or over a dense cache."""
    cache = options.get("cache")
    return 4 if isinstance(cache, PagedKV) and cache.page_size == 4 and cache.prefix_cache is not False else 0


def measured_decoder(**fields) -> CausalTransformer:
    """The mixed step's decoder: 256 words, 32 wide and two layers, whose scores spread enough to measure."""
    return CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=64,
                             max_seq_len=64, dtype="float32", **fields)


GREEDY = Sampling(temperature=0, pad_token_id=0)
"""A greedy draw that stops at its budget alone."""


def measured_task(model: CausalTransformer, sampling: Sampling = GREEDY, **controls) -> TextGeneration:
    """A task over `model`'s drawn weights that stops at its budget alone, greedy unless `sampling` says."""
    return TextGeneration(model, initialized(model),
                          sampling=sampling, **controls)


ARITHMETIC = {
    "sampled": (lambda: measured_task(measured_decoder(), Sampling(temperature=0.8, top_k=5, pad_token_id=0)),
                {"slots": 3, "capacity": 64}, (Served(7), Served(5), Served(9)), 3),
    "several-steps-over-pages": (
        lambda: measured_task(measured_decoder()),
        {"slots": 3, "capacity": 64, "cache": PagedKV(page_size=16, pages=12), "decode_steps": 3},
        (Served(7), Served(5), Served(9)), 8),
    "a-parallel-hybrid": (
        lambda: measured_task(parallel_hybrid_model(vocab_size=256)),
        {"slots": 2, "capacity": 64, "cache": PagedKV(page_size=4, pages=40)},
        (Served(12), Served(9), Served(12, flipped=(6,))), 8),
    "speculative-blocks": (
        lambda: measured_task(measured_decoder(num_nextn_predict_layers=1),
                              dataclasses.replace(GREEDY, strategy=Speculative(block=3))),
        {"slots": 3, "capacity": 64}, (Served(7), Served(5), Served(9)), 8),
}
"""The cells of a server's arithmetic no other sized site holds (`assert_served_as_exact`), by name: the task,
the serving options, the requests and the tokens each draws. A served likelihood is the server's own
program's, so the scenarios of this file hold their draws to the lone task's exactly
(`assert_same_draws`) and these cells, with the sized sites around them, hold the likelihoods over the
dimensions that change the server's sums: the cache's layout (dense here and in the mixed step's site,
pages of 16 here, pages of 4 in the hybrid sites), a prefill whole or in pieces (the hybrid in-pieces
site), a prefix read or not (the hybrid sites), one decode step a call or several, a greedy draw or a
sampled one (whose behavior likelihood is held too), a row of attention alone or with a layered or a
parallel recurrent state, requests alone or mixed mid-flight, speculative blocks, and the meshes
(`test_a_server_on_a_mesh_draws_what_each_request_draws_alone`, the prefill mesh's site below). The weights'
form (packed, quantized, adapted, reloaded) is none of them: served and lone run the same weights. A
quantized cache (`KVCache.quantized`), which rounds every step's attention operands, has cells of its own
(`QUANTIZED_CACHES`)."""
ARITHMETIC_SEEDS = {"sampled": 256, "several-steps-over-pages": 64, "a-parallel-hybrid": 128}
PREFILL_MESH_SEEDS = 64
"""Each cell's declared seeds and the prefill mesh's, sized paired by `seeds_for` on armada's CPUs
(2026-11-12, eg-serving-cells at 6d599746e47); the speculative blocks' 64 their mark's, their sites drawn
in armada's map tasks of 32 (`check1_shards`: whole, CI's took 158 s, train 1003 at de27b8e32, row 7446)."""


@attending("reference")
@pytest.mark.parametrize("cell", [
    *ARITHMETIC_SEEDS,
    pytest.param("speculative-blocks", id="speculative-blocks",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32))])
def test_a_server_scores_its_draws_as_a_full_forward_over_its_arithmetic(cell, request):
    """Each cell of `ARITHMETIC`: every request draws what the lone task draws, and its likelihoods are on
    par with a full forward's from the float64 twin (check 1)."""
    bound, serving, requests, budget = ARITHMETIC[cell]
    seeds = ARITHMETIC_SEEDS[cell] if cell in ARITHMETIC_SEEDS else marked_seeds(request)
    assert_served_as_exact(bound(), requests, f"served arithmetic: {cell}", serving=serving, budget=budget,
                           seeds=(seeds,) * 2)


QUANTIZED_CACHES = {
    "int8": ({"slots": 2, "capacity": 64, "cache": DenseKV(KVCache(quantized="int8"))},
             (Served(7), Served(5), Served(9)), None),
    "float8-over-pages": ({"slots": 2, "capacity": 64, "decode_steps": 3,
                           "cache": PagedKV(layout=KVCache(quantized="float8_e4m3fn", page_size=4, pages=12),
                                            prefix_cache=False)},
                          (Served(7), Served(5), Served(9)), None),
    "int8-over-a-shared-prefix": ({"slots": 2, "capacity": 64,
                                   "cache": PagedKV(layout=KVCache(quantized="int8", page_size=4, pages=24),
                                                    prefix_cache=True)},
                                  (Served(7), Served(5), Served(9, flipped=(4,))), (0, 4, 4)),
}
"""The cells of a server over a quantized cache (`assert_served_through_its_cache_as_exact`), by name: its
serving options, its requests, served one a round, and where it keeps a prefix cache, the prompt tokens each
round reads from earlier rounds' pages. Each format's own arithmetic: int8 codes of keys in the Hadamard
rotation, which every query takes, in a dense cache, a decode step a call; float8 codes of the keys as given,
in pages of four whose scales a read gathers through each row's table, three decode steps a call; int8 pages
of four a later prompt reads where an earlier request wrote them, its first page's codes the first request's
(ledger 6007): each prompt a prefix of the draw's row but the last's fifth token, so each later prompt shares
the first page and no other, whatever the earlier requests drew."""
QUANTIZED_CACHE_BUDGET = 8
"""Each quantized-cache cell's tokens each request draws."""


@attending("reference")
@pytest.mark.parametrize("cell", [
    pytest.param("int8", id="int8", marks=pytest.mark.check1_shards(seeds=128, per_task=32)),
    pytest.param("float8-over-pages", id="float8-over-pages",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    pytest.param("int8-over-a-shared-prefix", id="int8-over-a-shared-prefix",
                 marks=pytest.mark.check1_shards(seeds=128, per_task=32))])
def test_a_server_scores_its_draws_over_a_quantized_cache_as_its_rounding_does(cell, request):
    """Each cell of `QUANTIZED_CACHES`: the server's draws score on par with the decoder's own cached decode
    of them through a cache of the same format, each held to the float64 forward that reads the codes and
    scales its cache held (check 1, followed), over its mark's declared seeds (`marked_seeds`), sized paired
    by `seeds_for` on armada's CPUs (2026-11-14, kvq-size-1 at 021c8ff5a4c; the shared prefix's
    prefix-size-1 at bfe8c21f164). Each cell's draws run in armada's map tasks of 32: whole, CI's int8
    cell took 123 to 240 s, its shared prefix's 122 to 147 s and float8's pages 73 to 106 s (CI at mains
    3e5b75d3c to 599a23f5d, row 6971)."""
    serving, requests, hits = QUANTIZED_CACHES[cell]
    assert_served_through_its_cache_as_exact(measured_task(measured_decoder()), requests,
                                             f"served arithmetic: a quantized cache, {cell}", serving=serving,
                                             budget=QUANTIZED_CACHE_BUDGET, seeds=marked_seeds(request),
                                             hits=hits)


@attending("reference")
@pytest.mark.mesh(devices=3)
def test_a_server_that_prefills_on_a_mesh_of_its_own_scores_its_draws_as_a_full_forward():
    """Disaggregated serving's arithmetic: prompts prefilled on two devices of their own, their rows' state
    moved to the decoding device, draw what the lone task draws and score it on par with a full forward's
    from the float64 twin (check 1)."""
    prefilling = MeshSpec(fsdp=2).build(jax.devices()[1:3])
    assert_served_as_exact(measured_task(measured_decoder()), (Served(7), Served(5), Served(9)),
                           "served arithmetic: a prefill mesh",
                           serving={"slots": 3, "capacity": 64, "prefill_mesh": prefilling}, budget=8,
                           seeds=(PREFILL_MESH_SEEDS,) * 2)


@pytest.mark.mesh(devices=3)
def test_a_server_prepares_its_prefills_on_a_mesh_of_their_own_running_none():
    """A server that prefills on a mesh of its own, prepared for a prompt (`Server.prepare`), compiles that
    prefill and the step that takes its rows and runs neither (row 19422: it ran a prefill of empty rows and
    moved them to know their shapes); the prompt served then compiles no step and draws what it draws
    alone."""
    from process_support import compiled_while

    class Watched(Server):
        """A server that keeps the prefills it runs, by their sizes."""

        prefilled: ClassVar[list] = []

        def _prefilled_apart(self, admission, size):
            self.prefilled.append(size)
            return super()._prefilled_apart(admission, size)

    lone = task(capacity=64)
    server = Watched.from_task(lone, slots=2, capacity=64, admission=1,
                               prefill_mesh=MeshSpec(fsdp=2).build(jax.devices()[1:3]))
    server.prepare([len(PROMPTS[0])])
    assert not Watched.prefilled
    with compiled_while(Server, "step") as compiled:
        ticket = server.submit(PROMPTS[0], 8, key=0)
        server.run()
    assert len(Watched.prefilled) == 1
    assert not [name for name in compiled if "step" in name or "prefill" in name], compiled
    assert_same_draws(ticket.result(), lone(PROMPTS[0], 8, key=0))


@pytest.mark.parametrize("temperature, decode_steps, keys, drafter",
                         [(0.0, 1, None, "depth"), (1.0, 4, None, "depth"), (1.0, 4, "rbg", "depth"),
                          (0.0, 1, None, "loop")],
                         ids=["greedy", "sampled-four-steps", "sampled-four-steps-rbg", "greedy-loop"])
def test_a_server_drafts_speculative_blocks_as_a_lone_call_does(temperature, decode_steps, keys, drafter):
    """A task whose strategy is speculative blocks (`Speculative`) serves them: each iteration every row
    drafts with the model's prediction depth, or a looped model's first passes (`draft_passes`), verifies and
    emits a block, rows of different widths and budgets beside one another, seated mid-flight, ending inside
    a call, and every request draws what its lone task call draws, greedy or sampled, the sampled ones under
    counter-based row keys too, as the RBG implementation keys them (3617: every row's own stream, whatever
    slot it sits in, where vmap would draw them all from the first), served outside the context that made
    RBG the default, as an engine's thread serves it (3943; row 17578: rows a loop's passes drafted for,
    seated beside drafted ones, held no pending token's leaf); and over a pool of pages of four, each row
    taking its pages as its blocks reach them and the pool's rows outgrowing it, a block's rejected keys left
    past its row's cursor in its own pages (`staged_steps.committed`), every request draws the same."""
    from dew.nn.backbones.decoder_stack import Loop

    if drafter == "depth":
        model, plan = decoder().clone(max_seq_len=128, num_nextn_predict_layers=1), Speculative(block=3)
    else:
        model = decoder().clone(max_seq_len=128, loop=Loop(3, step_norm=False))
        plan = Speculative(block=3, draft_passes=2)
    # Drawn under one compile: op by op, the draw was 22 s of the greedy case's 122 (row 12454).
    params = nn.unbox(jax.jit(model.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    bound = TextGeneration(model, params, RunProcessor(Digits()),
                           sampling=Sampling(temperature=temperature, strategy=plan))
    with contextlib.nullcontext() if keys is None else jax.default_prng_impl(keys):
        alone = workload(bound)
        server = Server.from_task(bound, slots=4, capacity=128, admission=2, decode_steps=decode_steps)
    # Prompts prefill in the blocks' own verify (row 19031), over the pool below too.
    assert server.mixed_refusal is None, server.mixed_refusal
    server, tickets = served_by(server)
    for ticket, lone in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), lone)
    pooled = PagedKV(page_size=4, pages=8, prefix_cache=False)
    with contextlib.nullcontext() if keys is None else jax.default_prng_impl(keys):
        paged = Server.from_task(bound, slots=4, capacity=128, admission=2, decode_steps=decode_steps,
                                 cache=pooled)
    assert paged.mixed_refusal is None, paged.mixed_refusal
    paged, tickets = served_by(paged)
    for ticket, lone in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), lone)


@pytest.mark.distributed
@pytest.mark.parametrize("paged, interleaved", [(False, False), (True, False), (False, True)],
                         ids=["dense", "paged", "interleaved"])
def test_a_server_over_a_pool_draws_what_each_request_draws_alone(tmp_path, paged, interleaved):
    """One server over a mesh that spans two processes, each seating and reading its own groups of rows and
    the pool stepping it together, each step's admission, captures and restores agreed: a round of requests on
    the second process alone, then one on both with the widest on the second, serves every request what one
    process serving them all draws, over a dense cache and a hybrid stack's paged one sharing prompt pages and
    the recurrent states kept at them, and over a mesh that takes the processes' devices in turn, as a slice's
    ring may, so neither's lie together in it; and an engine, which steps one process's kinds, refuses the
    pooled server (ledger 1423)."""
    from pathlib import Path

    from process_support import run_pools

    worker = Path(__file__).with_name("serving_worker.py")
    reports, [single] = run_pools(
        ("pooled_server", tmp_path / "pool", 2,
         {"script": worker, "devices": 2, "fsdp_size": 4, "paged": paged or None,
          "interleaved": interleaved or None}),
        ("pooled_server", tmp_path / "single", 1,
         {"script": worker, "devices": 1, "fsdp_size": 1, "paged": paged or None}),
        timeout=300)
    assert {**reports[0]["drawn"], **reports[1]["drawn"]} == single["drawn"]
    assert [report["engine"] for report in (*reports, single)] == ["refuses it", "refuses it", "takes it"]
    # The last process's second round read its first round's prefix pages and the states kept at them.
    assert (reports[1]["shared"] > 0) == paged


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("mesh, options", [
    (MeshSpec(), {}),
    (MeshSpec(tensor=2), {"cache": PagedKV(page_size=4, pages=64, prefix_cache=True), "chunk": 3}),
    (MeshSpec(fsdp=2, tensor=2), {"cache": PagedKV(page_size=16, pages=16), "decode_steps": 4}),
    (MeshSpec(sequence=2), {"cache": PagedKV(page_size=4, pages=64), "chunk": 4, "attention": "template"}),
], ids=["data", "data-tensor-chunked-prefix", "data-fsdp-tensor-paged-four-steps", "data-sequence-chunked"])
def test_a_server_on_a_mesh_draws_what_each_request_draws_alone(mesh, options):
    """Weights placed on a mesh serve on it: the slots and the pool's pages
    split over the row axes, one group of rows per device group, the heads
    over the tensor axis, and on a sequence axis each prompt's chunk and cache
    whole (`sharding.whole`): its attention the template's, which maps over the
    mesh's shards, none of its operands split over the positions its exchange no
    longer gathers (row 17061: each shard attended its own keys). Every row is still the lone
    single-device call, a chunked prompt included, and the repeated prompt starts from the page the
    first one published in its group: over weights drawn from each declared
    seed, its tokens, lengths and terminations are the lone call's, its
    behaviour log-likelihoods (the greedy policy's, exactly zero) and the
    likelihood arrays' fill past each row's length are the lone call's bit for
    bit, and its log-likelihoods are as exact as the lone call's (check 1),
    truth the float64 model's on the lone call's tokens."""
    from dew.nn.kernels.generation import chosen

    layout = Layout(min_shard=1, tolerance=1.0)
    rows = [*zip(PROMPTS, BUDGETS, strict=True), (PROMPTS[2], BUDGETS[2])]
    attention = options.get("attention")
    options = {name: value for name, value in options.items() if name != "attention"}

    @functools.cache
    def drawn(seed):
        """The lone calls' and the mesh server's rows over the weights `seed` draws."""
        bound = task()
        bound = bound.bind(initialized(bound.model, key=seed))
        alone = [generation.host() for generation in workload(bound)]
        with boxed(decoder_axes(bound.model)):
            placed = bound.bind(place(bound.variables, mesh, layout))
        with contextlib.nullcontext() if attention is None else chosen(attention=attention):
            server, tickets = served_alongside(placed, slots=8, admission=8, **options)
        assert_sharded(placed.variables["params"], server.mesh)
        assert server.groups == jax.device_count() // (mesh.tensor * mesh.sequence)
        # Prompts prefill in the rows' own forward over several groups of rows as over one (row 19415).
        assert server.mixed_refusal is None, server.mixed_refusal
        assert server.prefix_hits == shared_page(options)
        if "cache" in options:
            pool = next(leaf for leaf in jax.tree.leaves(server.cache) if leaf.ndim == 4)
            pages = pool.sharding.spec[1]
            assert ((pages,) if isinstance(pages, str) else tuple(pages)) == tuple(
                axis for axis in BATCH_AXES if server.mesh.shape[axis] > 1)
        return bound, [*alone, alone[2]], [ticket.result().host() for ticket in tickets]

    def likelihoods(generations):
        return {"raw": np.concatenate([generation.raw_log_probs[0, :generation.lengths[0]]
                                       for generation in generations])}

    @as_given
    def served(seed):
        _, alone, rows_served = drawn(int(seed))
        for row, lone in zip(rows_served, alone, strict=True):
            for field in ("tokens", "lengths", "terminated", "behavior_log_probs"):
                np.testing.assert_array_equal(getattr(row, field), getattr(lone, field))
            np.testing.assert_array_equal(row.raw_log_probs[0, row.lengths[0]:],
                                          lone.raw_log_probs[0, lone.lengths[0]:])
        return likelihoods(rows_served)

    @as_given
    def truth(seed):
        """The float64 model's raw log-likelihood of each lone row's tokens, teacher-forced."""
        bound, alone, _ = drawn(int(seed))
        with jax.enable_x64(new_val=True):
            model = bound.model.clone(dtype=jnp.float64)
            params = float64_held(bound.variables)
            picked = []
            for (prompt, _), lone in zip(rows, alone, strict=True):
                ids = Digits().encode(prompt)
                drawn_ids = lone.tokens[0, lone.prompt_width:lone.prompt_width + lone.lengths[0]]
                sequence = jnp.asarray([*ids, *drawn_ids.tolist()], jnp.int32)[None]
                log_probs = jax.nn.log_softmax(model.apply(params, sequence)[0], axis=-1)
                picked.append(np.asarray(log_probs[np.arange(len(ids) - 1, len(ids) - 1 + len(drawn_ids)),
                                                   drawn_ids]))
        return {"raw": np.concatenate(picked)}

    assert_as_exact(served, as_given(lambda seed: likelihoods(drawn(int(seed))[1])),
                    lambda seed: (np.int32(seed),), f"a server on {mesh}", seeds=MESH_SEEDS, truth_fn=truth)


def speculating_expert_tasks(dispatch: str) -> tuple[TextGeneration, TextGeneration]:
    """A one-layer decoder of a four-expert mixture beside a draft layer, greedy in speculative blocks of
    three: its lone task on one device, and its task over the same weights placed on an expert mesh of
    four, its mixture dispatching as `dispatch`."""
    model = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=128, dtype="float32", num_nextn_predict_layers=1,
                              mixture=Mixture(experts=4, top_k=2, dispatch="global"))
    params = nn.unbox(jax.jit(model.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    sampling = Sampling(temperature=0, eos_token_ids=EOS, strategy=Speculative(block=3))
    lone = TextGeneration(model, params, RunProcessor(Digits()), sampling=sampling)
    with boxed(decoder_axes(model)):
        placed = place(params, MeshSpec(expert=4), Layout(min_shard=1, tolerance=1.0))
    served = TextGeneration(model.clone(mixture=Mixture(experts=4, top_k=2, dispatch=dispatch)), placed,
                            RunProcessor(Digits()), sampling=sampling)
    return lone, served


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("dispatch", ["global", "exchange"])
def test_a_speculating_server_on_an_expert_mesh_drafts_what_one_device_drafts(dispatch):
    """Speculative blocks served on an expert mesh: each block's draws are checked before the next block's
    model call, which runs the mixture's dispatch (the exchange in a shard_map), and every request draws
    what its lone call draws on one device, several steps a call."""
    lone, served = speculating_expert_tasks(dispatch)
    alone = workload(lone)
    server, tickets = served_alongside(served, slots=8, admission=8, decode_steps=4)
    assert_sharded(served.variables["params"], server.mesh)
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)


def banked_task(sampling: Sampling, *, layers: int = 4, devices: int = 1) -> TextGeneration:
    """A scanned MoE decoder's task over a banked store (`dew.inference.banks.HeldBanks.place`, the run's
    `layers` weights one array a leaf, `layers_0_3`), on one device, as the task's lone calls run (a mesh
    over the suite's devices splits the slots), or on a mesh of the last `devices` rows' devices."""
    scanned = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=layers, num_heads=2, head_dim=8,
                                mlp_features=32, max_seq_len=128, dtype="float32",
                                mixture=Mixture(experts=4, top_k=2))
    weights = jax.jit(scanned.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    mesh = MeshSpec(fsdp=devices).build(jax.devices()[-devices:] if devices > 1 else jax.devices()[:1])
    banked = HeldBanks(weights).place(scanned, mesh=mesh)
    return TextGeneration(scanned, banked, RunProcessor(Digits()), sampling=sampling)


@pytest.mark.parametrize("drafts", [False, True], ids=["sampled", "drafted"])
@pytest.mark.parametrize("paged", [True, False], ids=["paged", "dense"])
def test_an_offloaded_cache_serves_what_a_resident_one_serves(paged, drafts):
    """A server whose keys and values live in host memory (`KVCache.offloaded`, Hugging Face's offloaded
    cache), each layer's brought to the device for its step and written back after it, serves every
    request what the same server over a resident cache serves, its pool held in pinned host memory: the
    same program over the same values, moved and not recomputed, so the draws are the same bits. So does one
    drawing speculative blocks, whose prediction depth's own cache lies there too."""
    bound = task()
    if drafts:
        model = bound.model.clone(num_nextn_predict_layers=1)
        bound = TextGeneration(model, initialized(model), RunProcessor(Digits()),
                               sampling=dataclasses.replace(GREEDY, strategy=Speculative(block=3)))
    resident, offloaded = (Server.from_task(bound, slots=4, capacity=128, admission=2, cache=(
        PagedKV(layout=KVCache(page_size=16, offloaded=held)) if paged else DenseKV(KVCache(offloaded=held))))
                           for held in (False, True))
    pooled = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(offloaded.cache)
              if leaf_name(path) in POOLED]
    assert pooled and all(leaf.sharding.memory_kind == "pinned_host" for leaf in pooled)
    generations = []
    for server in (resident, offloaded):
        tickets = workload(server.submit)
        server.run()
        generations.append([ticket.result() for ticket in tickets])
    for mine, theirs in zip(*generations, strict=True):
        assert mine.text == theirs.text
        assert_same_generation(mine, theirs)


def test_a_decode_executable_binds_a_snapshot_including_unused_leaves():
    """A different parameter prefix reuses the physical program with the same dynamic inputs."""
    from dew.inference.serving_kernel import _bound_weights
    from dew.nn.kernels.options import program

    def project(parameters, x):
        return x @ parameters["weight"]

    inputs = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    first = {"unused": inputs, "weight": jnp.eye(4)}
    second = {**first, "weight": -first["weight"]}
    ready = program(project, keep_unused=True).executable(first, inputs)
    captured = _bound_weights(ready, first)
    np.testing.assert_array_equal(captured(inputs), inputs)
    np.testing.assert_array_equal(_bound_weights(ready, second)(inputs), -inputs)
    np.testing.assert_array_equal(ready(first, inputs), inputs)


def test_served_snapshots_release_bound_arguments_and_reuse_their_programs():
    """No bound weight survives release. Identically shaped replacements change the draws."""
    from dew.batch import unboxed

    model = decoder()
    params = unboxed(initialized(model))
    policy = task().sampling
    first = TextGeneration(model, params, RunProcessor(Digits()), sampling=policy)
    server = Server.from_task(first, slots=1, capacity=model.max_seq_len)
    prompt = PROMPTS[0]
    previous = server([prompt], 3, key=7)[0]
    programs = set(server._bindings)
    assert programs
    server.release()
    assert not server._bindings
    changed = jax.tree.map(lambda w: -w if jnp.issubdtype(w.dtype, jnp.floating) else w, params)
    server.reload(changed)
    loaded = server([prompt], 3, key=7)[0]
    assert set(server._bindings) == programs
    assert_same_draws(loaded, first.bind(changed)(prompt, 3, key=7))
    assert not np.array_equal(previous.host().raw_log_probs, loaded.host().raw_log_probs)


def test_a_server_draws_at_its_tasks_progress_and_at_each_version_it_loads():
    """A server built from a task that draws at a run's progress (a DEX decoder half way through its
    anneal, `TextGeneration.progress`) draws as the task does, and reloaded at another version's
    (`Server.reload`, as `NativeRolloutServer.load` reloads it) as the task at that progress does; one
    built at the run's end serves that end, refusing a run's progress, and a rollout server, which loads
    each run version at its progress, refuses it (ledger 2695)."""
    from dew.inference.rollouts import NativeRolloutServer
    from dew.nn.dex import DifferentialExtension
    from dew.nn.progress import END, Progress

    model = decoder().clone(max_seq_len=128).with_dex(DifferentialExtension(((0, (0, 1)),), anneal_steps=10))
    params = initialized(model)

    def at(updates: int | None) -> TextGeneration:
        progress = END if updates is None else Progress(jnp.asarray(updates, jnp.int32))
        return TextGeneration(model, params, RunProcessor(Digits()), sampling=task().sampling,
                              progress=progress)

    server = Server.from_task(at(5), slots=2, capacity=128)
    for actual, prompt in zip(server(PROMPTS[:2], 5, key=3), PROMPTS[:2], strict=True):
        assert_same_draws(actual, at(5)(prompt, 5, key=3))
    server.reload(params, Progress(jnp.asarray(1, jnp.int32)))
    for actual, prompt in zip(server(PROMPTS[:2], 5, key=3), PROMPTS[:2], strict=True):
        assert_same_draws(actual, at(1)(prompt, 5, key=3))
    assert not np.array_equal(at(5)(PROMPTS[0], 5, key=3).host().raw_log_probs,
                              at(1)(PROMPTS[0], 5, key=3).host().raw_log_probs)
    with pytest.raises(ValueError):
        Server.from_task(at(None), slots=2, capacity=128).reload(params, Progress(jnp.asarray(1, jnp.int32)))
    with pytest.raises(ValueError):
        NativeRolloutServer(Server.from_task(at(None), slots=2, capacity=128))


def test_a_rollout_server_serves_its_policys_eos_ids_however_many_criteria_hold_them():
    """A rollout's draws end on its policy's EOS ids or are cut short: a caller's criterion naming one of
    them beside the policy's own (`Sampling.criteria`) ends no draw the policy would not, so its server
    serves; one naming another id is refused (`NativeRolloutServer`)."""
    from dew.inference.rollouts import NativeRolloutServer
    from dew.sampling.decoding import EndOfSequence

    def served(also: int) -> NativeRolloutServer:
        sampling = Sampling(eos_token_ids=(1, 2), stopping=(EndOfSequence(jnp.asarray([also], jnp.int32)),))
        return NativeRolloutServer(Server.from_task(task(sampling), slots=2, capacity=128))

    served(1)
    with pytest.raises(ValueError):
        served(3)


WITHDRAWN_BUDGET = 24
"""The tokens a request draws that another withdraws as it draws: beside a 33-token prompt, four pages of 16,
which a pool of four holds once."""
WITHDRAWN_PROMPTS = ("1234567890" * 3 + "123", "9876543210" * 3 + "987", "2468013579" * 3 + "246")
"""Prompts of 33 tokens, each seated with its first draw in three pages of 16 (`PagedRows.seat`), so a pool of
four seats one at a time."""


def withdrawing_server(sampling: Sampling) -> Server:
    """A server of three slots over a pool of four pages of 16, which holds one request's pages at a time."""
    return Server.from_task(task(sampling), slots=3, capacity=128, cache=PagedKV(page_size=16, pages=4))


def test_a_request_withdrawn_as_it_draws_gives_its_slot_and_pages_to_the_next():
    """A request withdrawn as it draws (`Server.cancel`; row 17628: a rollout its scheduler cancelled kept its
    slot and its pages to its budget's end): the next step retires it, its ticket settled cancelled, and the
    request waiting for its pages seats in them and draws what it draws alone, no later call writing the
    withdrawn row's keys there; the server steps none of the budget the withdrawn row no longer draws. A
    request withdrawn as it waits never seats, and a wait on every ticket ends (its review: a cancelled
    future's waiters were never told). A request of two continuations withdrawn with one seated retires both;
    a failure after it settles every other request and leaves the withdrawn one's outcome (its review: the
    waiting continuation's ticket was settled twice, the sweep raising); the step retiring them seats the
    request waiting behind in the slot they left, its call driving it (row 17684: a call that drove no row
    ran first, the slot held until it was read). A one-slot server's only request
    withdrawn and the server run to its end: the next request seats at its first step and draws there (row
    17650: the slot stayed held until a step ran, an empty call the next request waited through)."""
    from concurrent.futures import CancelledError, wait

    sampling = Sampling(temperature=0.0)
    lone = task(sampling)
    server = withdrawing_server(sampling)
    running, waiting, dropped = (server.submit(prompt, WITHDRAWN_BUDGET, key=key)
                                 for key, prompt in enumerate(WITHDRAWN_PROMPTS))
    server.step()
    server.step()
    assert running.running() and (server.occupancy, server.queued) == (1, 2)
    server.cancel(dropped)
    server.cancel(running)
    server.run()
    with pytest.raises(CancelledError):
        running.result()
    assert dropped.cancelled() and not wait([running, waiting, dropped], timeout=0).not_done
    assert_same_draws(waiting.result(), lone(WITHDRAWN_PROMPTS[1], WITHDRAWN_BUDGET, key=1))
    assert server.steps < 2 * WITHDRAWN_BUDGET, server.steps

    paired = Server.from_task(dataclasses.replace(lone, n=2), slots=1, capacity=128)
    both, behind = (paired.submit(prompt, WITHDRAWN_BUDGET, key=key)
                    for key, prompt in enumerate(PROMPTS[2:4]))
    paired.step()
    paired.step()
    # One continuation of the first seated, its other and both of the second's waiting.
    assert both.running() and (paired.occupancy, paired.queued) == (1, 3)
    paired.cancel(both)
    paired.step()
    # Both of the first's retired, and one of the second's seated in the slot its row left, the other waiting.
    assert behind.running() and (paired.occupancy, paired.queued) == (1, 1)
    failure = RuntimeError("a device check failed")
    paired.fail(failure)
    with pytest.raises(CancelledError):
        both.result()
    assert behind.exception() is failure

    single = Server.from_task(lone, slots=1, capacity=128)
    alone = single.submit(PROMPTS[2], WITHDRAWN_BUDGET, key=0)
    single.step()
    single.step()
    assert alone.running()
    single.cancel(alone)
    single.run()
    after = single.submit(PROMPTS[3], WITHDRAWN_BUDGET, key=1)
    single.step()
    assert after.running() and (single.occupancy, single.queued) == (1, 0)
    single.run()
    assert_same_draws(after.result(), lone(PROMPTS[3], WITHDRAWN_BUDGET, key=1))

    # Its running request withdrawn and the one queued behind it cancelled, the step runs no call (row
    # 17725: the queue read before the seating dropped the cancelled request launched a call of no row).
    emptied = Server.from_task(lone, slots=1, capacity=128)
    running = emptied.submit(PROMPTS[2], WITHDRAWN_BUDGET, key=0)
    emptied.step()
    emptied.step()
    queued = emptied.submit(PROMPTS[3], WITHDRAWN_BUDGET, key=1)
    emptied.cancel(running)
    queued.cancel()
    steps = emptied.steps
    emptied.step()
    assert emptied.steps == steps and (emptied.occupancy, emptied.queued) == (0, 0), emptied.steps


PREEMPTED_BUDGET = 12
"""The tokens each of `PROMPTS` draws over a pool of eight pages of 4: three rows seat in it, their draws
outgrow it."""


def alternating() -> Sampling:
    """A sampled policy under a repetition penalty and a grammar alternating odd and even ids (`Grammar`), a
    preempted row's draws read again as its history and its grammar state."""
    from dew.sampling.guided import Grammar
    from dew.sampling.strategies import Sample

    classes = jnp.asarray(np.arange(VOCAB) % 2, jnp.int32)
    transitions = jnp.asarray([[1, 2], [-1, 2], [1, -1]], jnp.int32)
    return Sampling(temperature=0.8, repetition_penalty=1.25, strategy=Sample(Grammar(transitions, classes)))


@pytest.mark.parametrize("sampling, decode_steps", [
    (Sampling(temperature=0.0), 1), (Sampling(temperature=0.0), 2), (alternating(), 1),
], ids=["greedy", "greedy-two-steps", "sampled-penalized-guided"])
def test_a_pool_its_rows_outgrow_preempts_the_row_seated_last_which_draws_what_it_draws_alone(
        sampling, decode_steps):
    """A server of three slots over a pool of eight pages of 4, which its rows' prompts seat in, each row
    taking its pages as its draws reach them (`PagedRows.grow`), and which their draws outgrow: the pool
    preempts the row seated last (`Server._preempted`), which prefills its prompt and its draws again and
    draws on from them, at its step, its key, its history and its grammar state (`Admission.steps`), the
    draws a call in flight made there read by no row; every request draws what it draws alone, at one or
    two iterations a call, greedily, or sampled under a repetition penalty and a grammar."""
    lone = task(sampling)
    server = Server.from_task(lone, slots=3, capacity=128, decode_steps=decode_steps,
                              cache=PagedKV(page_size=4, pages=8))
    budgets = [PREEMPTED_BUDGET] * len(PROMPTS)
    tickets = workload(server.submit, budgets)
    server.run()
    assert server.preempted
    for ticket, alone in zip(tickets, workload(lone, budgets), strict=True):
        assert_same_draws(ticket.result(), alone)


def test_a_pool_of_one_page_serves_a_request_whose_footprint_fills_it():
    """A sampled request whose prompt fills a pool's one page of four and whose budget is one draw, which no
    step feeds, fits it (`written_slots`: four slots), is seated holding that page alone and draws what it
    draws alone; and one whose prompt fills its rows' whole capacity, 64 slots, with a budget of one fits
    them, as a lone call's cache does (row: admission, seating and the capacity check at its ingress charged
    a slot for every draw)."""
    for capacity, prompt, pages in ((8, "1234", 1), (64, "123456789" * 7 + "1", 16)):
        lone = task(Sampling(temperature=0.0), capacity=capacity)
        server = Server.from_task(lone, slots=1, capacity=capacity,
                                  cache=PagedKV(page_size=4, pages=pages, prefix_cache=False))
        ticket = server.submit(prompt[:capacity], 1, key=0)
        server.run()
        assert_same_draws(ticket.result(), lone(prompt[:capacity], 1, key=0))


def test_a_prompt_seated_behind_an_unadmitted_writer_of_its_page_computes_its_own_keys():
    """Three slots over a prefix cache of pages of four, one prompt a step (`admission=1`): of three requests
    seated in one step, the first prefills; the second, whose full first page the third shares, waits for a
    later step, so the third names no page of the second's as written this step (`Pages.reserve`'s `whole`),
    and withdrawn before its step, the second leaves the third to compute those keys itself, reading no
    prompt token from a page (`prefix_hits`), and it draws what it draws alone (row: the third read keys the
    withdrawn second never wrote)."""
    lone = task(Sampling(temperature=1.0))
    server = Server.from_task(lone, slots=3, capacity=128, admission=1,
                              cache=PagedKV(page_size=4, pages=24, prefix_cache=True))
    first, second, third = (server.submit(prompt, 6, key=key)
                            for key, prompt in enumerate(("98765", "1234567", "1234568")))
    server.step()
    server.cancel(second)
    server.run()
    assert server.prefix_hits == 0
    assert_same_draws(first.result(), lone("98765", 6, key=0))
    assert_same_draws(third.result(), lone("1234568", 6, key=2))


def test_speculative_rows_over_a_tight_pool_write_their_own_pages_alone_and_replay_their_unfed_draw():
    """Sampled speculative blocks (`Speculative(block=3)`) over pages of four. A row whose budget's last token
    would land past its footprint's pages (a prompt of three and a budget of six: eight slots, two pages)
    writes no slot past them, its verify feeding no token past its budget's last (`block_step`) and every
    table entry past a row's pages naming the null page (`NULL_PAGE`), so the row beside it, which holds the
    pool's first page, draws what it draws alone. A pool its rows outgrow preempts the row seated last, which
    seats again holding its last draw unfed (`Row.unfed`), as its next block feeds it first, and every
    request draws what it draws alone."""
    model = decoder().clone(max_seq_len=128, num_nextn_predict_layers=1)
    lone = TextGeneration(model, initialized(model), RunProcessor(Digits()),
                          sampling=Sampling(temperature=1.0, strategy=Speculative(block=3)))
    beside = Server.from_task(lone, slots=2, capacity=128, admission=2,
                              cache=PagedKV(page_size=4, pages=16, prefix_cache=False))
    first, short = beside.submit("1234567", 24, key=0), beside.submit("123", 6, key=1)
    beside.run()
    assert_same_draws(first.result(), lone("1234567", 24, key=0))
    assert_same_draws(short.result(), lone("123", 6, key=1))
    tight = Server.from_task(lone, slots=3, capacity=128,
                             cache=PagedKV(page_size=4, pages=8, prefix_cache=False))
    budgets = [PREEMPTED_BUDGET] * len(PROMPTS)
    tickets = workload(tight.submit, budgets)
    tight.run()
    assert tight.preempted
    for ticket, alone in zip(tickets, workload(lone, budgets), strict=True):
        assert_same_draws(ticket.result(), alone)


def test_speculative_rows_take_the_pages_of_their_kept_draws_and_their_calls_in_flight():
    """Sampled speculative blocks (`Speculative(block=4)`) over pages of four, long budgets: a row holds the
    pages of its prompt and its kept draws and of at most what the call in flight and the next write
    (`Row.held`, read back to its kept draws as each call is read, `Server._settle`), whatever its
    proposals' rejections, and draws what it draws alone (row 19309: its held slots grew by every call's
    whole block, rejected proposals among them, and a pool grew or preempted at the block's rate)."""
    from dew.inference.serving import PagedRows

    model = decoder().clone(max_seq_len=256, num_nextn_predict_layers=1)
    lone = TextGeneration(model, initialized(model), RunProcessor(Digits()),
                          sampling=Sampling(temperature=1.0, strategy=Speculative(block=4)))
    server = Server.from_task(lone, slots=2, capacity=256,
                              cache=PagedKV(page_size=4, pages=128, prefix_cache=False))
    rows = server.rows
    assert isinstance(rows, PagedRows)
    tickets = [server.submit(prompt, 96, key=index) for index, prompt in enumerate(("12", "98"))]
    while server.busy:
        server.step()
        for row in server._rows.values():
            if row.prefilled == len(row.prompt):
                kept = len(row.asked) + len(row.tokens)
                assert len(row.pages) <= rows.needed(kept + 2 * server.written), (kept, len(row.pages))
    for index, (ticket, prompt) in enumerate(zip(tickets, ("12", "98"), strict=True)):
        assert_same_draws(ticket.result(), lone(prompt, 96, key=index))


def paged_rows(server: Server):
    """The host side of `server`'s rows, which lie in pages."""
    from dew.inference.serving import PagedRows

    assert isinstance(server.rows, PagedRows)
    return server.rows


def long_rows(slots: int, kind: type[Server] = Server, **options):
    """A greedy task over rows of twice the measured crossover's capacity (`SHARED_PAGES_FROM`), a server of
    `slots` of them whose caller names no cache, one prompt admitted a step, and a request a slot: a prompt a
    little short of the crossover, whose draws reach past every slot's first pages."""
    from dew.inference.serving_caches import SHARED_PAGES_FROM

    capacity = 2 * SHARED_PAGES_FROM
    lone = task(Sampling(temperature=0.0), capacity=capacity)
    server = kind.from_task(lone, slots=slots, capacity=capacity, decode_steps=4, admission=1, **options)
    return lone, server, [(str(key + 1) * (SHARED_PAGES_FROM - 8), 24) for key in range(slots)]


def test_a_server_pages_long_rows_itself_its_pool_growing_and_its_steps_reading_them_to_their_reach():
    """A server whose caller names no cache, over rows of twice the measured crossover's capacity
    (`SHARED_PAGES_FROM`), pages its rows itself (`_laid`): its pool begins at every slot's crossover of
    pages and doubles as its rows' draws reach past them (`Server._grow_pool`), each decoding step reading its
    rows to the power of two their slots reach (`Dense.reach`), and every request draws what it draws alone.
    Prepared for its prompts' length (`Server.prepare`), no step compiles, the ones that grow the pool among
    them (row 19337: each growth compiled every step again as its rows waited); a stack of recurrent mixers
    alone, which keeps no keys to page, holds its rows whole."""
    from process_support import compiled_while

    from dew.inference.serving_caches import SHARED_PAGES_FROM, served_layout

    lone, server, requests = long_rows(2)
    (pool,) = paged_rows(server).pages
    begun = pool.count
    server.prepare([len(prompt) for prompt, _ in requests])
    with compiled_while(Server, "step") as compiled:
        tickets = [server.submit(prompt, budget, key=key) for key, (prompt, budget) in enumerate(requests)]
        server.run()
    assert begun < pool.count and not server.preempted
    assert not compiled, compiled
    for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, requests, strict=True)):
        assert_same_draws(ticket.result(), lone(prompt, budget, key=key))
    recurrent = decoder("recurrent").clone(max_seq_len=SHARED_PAGES_FROM)
    laid = served_layout(TextGeneration(recurrent, initialized(recurrent)), SHARED_PAGES_FROM)
    assert laid is not None and laid.page_size is None


@pytest.mark.parametrize("rounds, sizes, prepared",
                         [([(300, 300), (800, 800)], (16, 32), True), ([(300, 800)], (32,), True),
                          ([(300, 300), (800, 800)], (16, 32), False)],
                         ids=["a-size-at-a-time", "past-a-size", "compiled-behind"])
def test_a_pool_grows_through_every_size_its_rows_reach(rounds, sizes, prepared, monkeypatch):
    """A pool of two rows that begins at eight pages and may hold 32 grows to 16 and then to 32 as its rounds'
    prompts lengthen, or to 32 at once where one round needs it, its rows' state moved from the size it held:
    each request draws what it draws alone. Prepared for its prompts (`Server.prepare`), no step compiles at
    any size; prepared for none, each next size compiles behind the steps in turn."""
    from process_support import compiled_while

    from dew.inference import serving, serving_caches

    for module in (serving, serving_caches):
        monkeypatch.setattr(module, "SHARED_PAGES_FROM", 256)
    lone = task(Sampling(temperature=0.0), capacity=1024)
    server = Server.from_task(lone, slots=2, capacity=1024, decode_steps=4, admission=1)
    (pool,) = paged_rows(server).pages
    assert (pool.count, paged_rows(server).most) == (8, 32)
    if prepared:
        server.prepare({length for lengths in rounds for length in lengths})
    grown = []
    with compiled_while(Server, "step") as compiled:
        for lengths in rounds:
            requests = [(str(key + 1) * length, 24) for key, length in enumerate(lengths)]
            tickets = [server.submit(prompt, budget, key=key)
                       for key, (prompt, budget) in enumerate(requests)]
            # The first row seated and drawing, the size compiling behind it, if any, waited for: the second
            # row then takes its pages of the larger pool.
            server.step()
            server.step()
            if server._ahead is not None:
                server._ahead[1].join()
            server.run()
            grown.append(pool.count)
            for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, requests, strict=True)):
                assert_same_draws(ticket.result(), lone(prompt, budget, key=key))
    assert tuple(grown) == sizes and not server.preempted
    assert not prepared or not compiled, compiled


def test_a_released_server_frees_its_weights_while_a_larger_pool_compiles():
    """`Server.release` frees the server's copy of its weights with the pool's next size still compiling
    behind its steps: that compile takes their shapes alone (it held the arrays until it ended, on the device
    beside a trainer's step); and the server, handed weights again, serves on."""
    import gc
    import threading
    import weakref

    compiling, released = threading.Event(), threading.Event()

    class Paused(Server):
        """A server whose larger pool's compile, holding what it was given, waits for its release."""

        def _programs(self, model, shapes, weights):
            if threading.current_thread().name == "serving-pool-ahead":
                compiling.set()
                released.wait()
            return super()._programs(model, shapes, weights)

    lone, server, requests = long_rows(2, kind=Paused)
    server.variables = jax.tree.map(jnp.copy, server.variables)
    held = [weakref.ref(leaf) for leaf in jax.tree.leaves(server.variables)]
    server._compile_ahead(2 * paged_rows(server).pages[0].count)
    assert server._ahead is not None and compiling.wait(60)
    _, behind, _ = server._ahead
    ticket = server.submit(requests[0][0][:200], 4, key=0)
    server.run()
    ticket.result()
    server.release()
    gc.collect()
    alive = [leaf().shape for leaf in held if leaf() is not None]
    released.set()
    behind.join()
    assert not alive, alive
    server.reload(lone.variables)
    prompt, budget = requests[0]
    ticket = server.submit(prompt, budget, key=0)
    server.run()
    assert_same_draws(ticket.result(), lone(prompt, budget, key=0))


def test_a_growing_pools_next_size_compiles_behind_the_steps_and_a_row_alone_waits_for_it():
    """A server prepared for nothing compiles its pool's next size on a thread of its own once its rows hold
    half the pool, and the steps after take it as it is ready: the stepping thread compiles nothing more, the
    pool grown and every request drawing what it draws alone, one that waited for a slot with a prompt of a
    length no step had admitted among them (row 19418). A request whose prompt alone outgrows the first pool,
    with no row to run beside it, waits for the size that holds it and draws so too."""
    from process_support import compiled_on_this_thread

    from dew.inference.serving_caches import SHARED_PAGES_FROM

    lone, server, requests = long_rows(2)
    requests.append(("3" * 300, 8))
    (pool,) = paged_rows(server).pages
    begun = pool.count
    tickets = [server.submit(prompt, budget, key=key) for key, (prompt, budget) in enumerate(requests)]
    # Both rows seated, one a step: the pool is held whole.
    server.step()
    server.step()
    assert server._ahead is not None
    _, _, compiled_ahead = server._ahead
    compiled_ahead.result()
    with compiled_on_this_thread() as compiled:
        server.run()
    assert begun < pool.count and not server.preempted
    assert not [name for name in compiled if "step" in name or "grown" in name], compiled
    for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, requests, strict=True)):
        assert_same_draws(ticket.result(), lone(prompt, budget, key=key))

    lone, server, _ = long_rows(1)
    prompt = "12" * (SHARED_PAGES_FROM // 2 + 32)
    ticket = server.submit(prompt, 4, key=0)
    server.run()
    assert_same_draws(ticket.result(), lone(prompt, 4, key=0))


def test_a_row_reaching_further_waits_on_no_decoding_step_to_compile():
    """A server that prepared nothing, whose row draws past the slots its first decoding steps read: each step
    runs one already compiled, that of every slot until the shorter one its rows need has compiled behind it
    (`Server._decode_ahead`), and the row draws what it draws alone."""
    class Watched(Server):
        """A server that keeps the decoding steps it would have waited on."""

        waited: ClassVar[list[tuple[int, int]]] = []

        def _read_to(self, said, *, counted):
            held = super()._read_to(said, counted=counted)
            if held not in {*self._over.decodes, (self.capacity, 1)}:
                self.waited.append(held)
            return held

    lone, server, requests = long_rows(1, kind=Watched)
    prompt, budget = requests[0]
    for key, text in enumerate((prompt, prompt[:100])):
        ticket = server.submit(text, budget, key=key)
        server.run()
        assert_same_draws(ticket.result(), lone(text, budget, key=key))
        if server._behind is not None:
            server._behind[1].result()
    assert not Watched.waited
    reaches = {call.placement.reach for call in server._calls.values() if call.admission is None}
    assert None in reaches and len(reaches) > 1


def test_a_prompt_cancelled_before_its_prefill_leaves_none_reading_the_pages_it_was_to_write():
    """Three prompts seated together on a device with room to prefill one a step, the last two sharing their
    first two pages, which the third names as the second is to write them in the same step: the second
    cancelled once it is put off, the third writes those pages itself and draws what it draws alone."""
    from concurrent.futures import CancelledError

    from dew.training.ahead import stand_in_gpus

    lone, shared = task(Sampling(), capacity=1024), "1234567" * 20
    requests = [("9" * 130, 4), (shared + "1", 6), (shared + "2", 12)]

    def seating() -> Server:
        return Server.from_task(lone, slots=4, capacity=1024,
                                cache=PagedKV(page_size=64, pages=64, prefix_cache=True))

    roomy = seating()
    limit = sum(admission_bytes(roomy, rows, 141) for rows in (1, 2)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        server = seating()
        tickets = [server.submit(prompt, budget, key=key) for key, (prompt, budget) in enumerate(requests)]
        server.step()
        assert server.occupancy == 3 and server.rows.chunk is None
        server.cancel(tickets[1])
        server.run()
    with pytest.raises(CancelledError):
        tickets[1].result()
    for key in (0, 2):
        assert_same_draws(tickets[key].result(), lone(*requests[key], key=key))


@pytest.mark.parametrize("cache", [DenseKV(), PagedKV(page_size=64)], ids=["dense", "paged"])
def test_a_server_admits_what_its_devices_have_room_for_and_cuts_a_prompt_too_long_for_them(cache):
    """On a device that states less memory than one long prompt's step takes, a server prefills that prompt in
    the pieces it has room for and as many short ones together as fit, launching no admission past its room,
    and every request draws what it draws alone; with no memory stated the same server takes each whole."""
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    requests = [("1234567" * 80, 6), *((str(digit) * 40, 9) for digit in range(1, 5))]

    def served() -> Server:
        server = Server.from_task(lone, slots=8, capacity=1024, cache=cache)
        tickets = [server.submit(prompt, budget, key=key) for key, (prompt, budget) in enumerate(requests)]
        server.run()
        for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, requests, strict=True)):
            assert_same_draws(ticket.result(), lone(prompt, budget, key=key))
        return server

    whole = served()
    assert whole.rows.chunk is None
    limit = sum(admission_bytes(whole, 1, width) for width in (560, 64)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        tight = served()
    sizes = {call.size for call in tight._calls.values() if call.size is not None}
    assert max(size.piece.width for size in sizes) < 560
    assert all(sum(tight._over.placed[size][0]) <= limit for size in sizes)
    assert max(size.rows for size in sizes) > 1


@pytest.mark.parametrize("cache", [None, PagedKV(page_size=16, pages=64)], ids=["dense", "paged"])
def test_a_server_cuts_its_pieces_below_a_tile_where_its_devices_have_room_for_no_more(cache):
    """On a device with room for less than one row's step at 64 tokens, the least width a prompt is padded to,
    a server prefills its prompts in shorter pieces, down to a token (row 19425: it stopped at 64 and launched
    the step it knew to pass its room), and each request draws what it draws alone."""
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    requests = [("1234567" * 20, 6), ("89" * 20, 9)]
    whole = Server.from_task(lone, slots=2, capacity=1024, cache=cache)
    with stand_in_gpus(jax.devices()[:1], admission_bytes(whole, 1, 64) - 1, share=1.0):
        server = Server.from_task(lone, slots=2, capacity=1024, cache=cache)
        tickets = [server.submit(prompt, budget, key=key) for key, (prompt, budget) in enumerate(requests)]
        server.run()
    assert max(call.size.piece.width for call in server._calls.values() if call.size is not None) < 64
    for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, requests, strict=True)):
        assert_same_draws(ticket.result(), lone(prompt, budget, key=key))


def test_a_server_reads_its_devices_room_at_each_admission():
    """Four prompts a server admitted together, the memory its device had then taken by another since: the
    next four go in fewer at a time (row 19435: the room was read once a size, and the step that passed it
    launched), and one too long for what is left in pieces, every request drawing what it draws alone; and
    once it is given back, four together and the long one whole again."""
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    server = Server.from_task(lone, slots=4, capacity=1024)

    def together() -> int:
        """The most prompts one step admitted of four that wait."""
        server._calls.clear()
        prompts = [str(digit) * 40 for digit in range(1, 5)]
        tickets = [server.submit(prompt, 4, key=key) for key, prompt in enumerate(prompts)]
        server.run()
        for key, (ticket, prompt) in enumerate(zip(tickets, prompts, strict=True)):
            assert_same_draws(ticket.result(), lone(prompt, 4, key=key))
        return max(call.size.rows for call in server._calls.values() if call.size is not None)

    assert together() == 4
    limit = sum(admission_bytes(server, rows, 40) for rows in (1, 4)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        assert together() < 4
    assert together() == 4

    prompt = "1234567" * 80

    def widest() -> int:
        """The widest piece one long prompt went in."""
        server._calls.clear()
        ticket = server.submit(prompt, 4, key=0)
        server.run()
        assert_same_draws(ticket.result(), lone(prompt, 4, key=0))
        return max(call.size.piece.width for call in server._calls.values() if call.size is not None)

    limit = sum(admission_bytes(server, 1, width) for width in (64, len(prompt))) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        assert widest() < len(prompt)
    assert widest() >= len(prompt)


@pytest.mark.parametrize("slots, fits, more", [(8, 2, 4), (6, 2, 4), (24, 16, 24)])
def test_a_prepared_server_compiles_nothing_to_learn_that_its_prompts_do_not_fit_together(slots, fits, more):
    """A prompt a slot, all at once, on a device with room to admit `fits` of them a step and not `more`, the
    next count of rows an admission takes, where the slots are a power of two or not: a server prepared for
    them admits as many as fit, no step compiles, neither to serve them nor to find what does not fit, and
    each request draws what it draws alone."""
    from process_support import compiled_while

    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    prompts = [str(1 + at % 9) * 40 for at in range(slots)]
    roomy = Server.from_task(lone, slots=slots, capacity=1024)
    limit = sum(admission_bytes(roomy, rows, 40) for rows in (fits, more)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        server = Server.from_task(lone, slots=slots, capacity=1024)
        server.prepare([40])
        with compiled_while(Server, "step") as compiled:
            tickets = [server.submit(prompt, 4, key=key) for key, prompt in enumerate(prompts)]
            server.run()
    assert not compiled, compiled
    assert max(call.size.rows for call in server._calls.values() if call.size is not None) == fits
    for key, (ticket, prompt) in enumerate(zip(tickets, prompts, strict=True)):
        assert_same_draws(ticket.result(), lone(prompt, 4, key=key))


def test_a_room_that_moves_cuts_a_prompt_to_a_handful_of_widths():
    """A piece padded to 4096 tokens, cut to what its devices have room for, whatever share of it that is:
    the widths it comes to are the powers of two, so a server beside a program whose memory comes and goes
    compiles a handful of steps, and the shortest piece there is where that is longer. What two widths say of
    each mesh, beside what a step places there whatever the piece's, sends it to the width that fits, or at
    once to the shortest where none comes to."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.inference.serving_room import Fit, shorter

    def one(width: int) -> AdmittedSize:
        return AdmittedSize(1, Piece(width))

    whole = one(4096)
    known = [{whole: [Fit(share / 4096, 4096)]} for share in range(4096)]
    assert {shorter(whole, 1, held) for held in known} == {1 << power for power in range(12)}
    assert {shorter(whole, 300, held) for held in known} == {300, 512, 1024, 2048}
    assert shorter(one(300), 300, {one(300): [Fit(0.5, 300)]}) is None
    # A mesh of its own with room to spare; the server's places 800 bytes whatever the piece, and 50 a 1024. A
    # piece that starts there runs over as many slots as it is wide.
    for starting in (one, lambda width: AdmittedSize(1, Piece(width, width))):
        for room, cut in ((850, 1024), (820, 256), (799, 1)):
            halves = {starting(width): [Fit(9.0, width), Fit(room / placed, placed)]
                      for width, placed in ((4096, 1000), (2048, 900))}
            assert shorter(starting(2048), 1, halves) == cut, (starting(2048), room)
    # A row's last piece, lent the slots of all before it, says nothing of a prompt that starts, nor does a
    # starting piece that fits of one its own width that goes on and does not.
    starts, tail = AdmittedSize(1, Piece(4096, 4096)), AdmittedSize(1, Piece(64, 32768, continues=True))
    assert shorter(starts, 1, {starts: [Fit(0.9, 1000)], tail: [Fit(0.6, 1500)]}) == 2048
    goes_on = AdmittedSize(1, Piece(4096, 32768, continues=True))
    assert shorter(goes_on, 1, {starts: [Fit(2.0, 1000)], goes_on: [Fit(0.3, 4000)]}) == 1024


def beside_a_prefill_device(lone, slots: int) -> Server:
    """A server of `lone`'s on the first device whose prompts prefill on the second."""
    return Server.from_task(lone, slots=slots, capacity=1024,
                            prefill_mesh=MeshSpec().build(jax.devices()[1:2]))


@pytest.mark.mesh(devices=2)
def test_a_prompt_no_cut_makes_room_for_beside_a_prefill_mesh_fails_after_few_steps_compiled():
    """A prompt whose rows no device of the server's own has room for however short its piece, beside a
    prefill mesh that has: the request fails for want of room once the piece was judged whole, cut and at its
    shortest, not at each half between."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)

    serving = functools.partial(beside_a_prefill_device, lone, slots=2)

    shortest = sum(serving()._terms(AdmittedSize(1, Piece(1, 1)))[1])
    with stand_in_gpus(jax.devices()[:1], shortest - 1, share=1.0):
        server = serving()
        ticket = server.submit("7" * 500, 4, key=0)
        server.run()
        with pytest.raises(MemoryError):
            ticket.result()
    assert len({size.piece.width for size in server._over.placed}) <= 3


def test_a_step_takes_the_rows_its_devices_come_to_have_room_for():
    """Which admission a step runs or compiles next (`serving_room.next_size`), of eight rows down to one:
    the first row says what one takes, and the second what a row adds, compiled though twice the first would
    not fit, so a step whose workspace is mostly the rows that draw takes as many as fit; none that is not to
    fit is compiled; and one already compiled that fits runs with no smaller one compiled to judge it by."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.inference.serving_room import Fit, expected_times, least_times, next_size

    eight, four, two, one = candidates = [AdmittedSize(rows, Piece(64)) for rows in (8, 4, 2, 1)]

    def settled(needs: dict[AdmittedSize, int], room: int, *compiled: AdmittedSize):
        """The size that runs in `room` of steps that take `needs`, and those compiled to settle it."""
        known = dict.fromkeys(compiled)
        while (size := next_size(candidates, {
                held: [Fit(room / needs[held], needs[held])] for held in known})
               ) is not None and size not in known:
            known[size] = None
        return size, [held for held in known if held not in compiled]

    beside = {one: 100, two: 104, four: 112, eight: 128}
    assert settled(beside, 150) == (eight, [one, two, eight])
    assert settled(beside, 120) == (four, [one, two, four])
    assert settled(beside, 101) == (one, [one, two])
    assert settled(beside, 99) == (None, [one])
    assert settled(beside, 150, eight) == (eight, [])
    assert settled(beside, 120, one, eight) == (four, [four])
    # Two that say as much of a third, which place different bytes: every process reads the same, whatever
    # order it lists them in.
    wide = AdmittedSize(4, Piece(256))
    tied = [(AdmittedSize(1, Piece(128)), [Fit(3.0, 100)]), (two, [Fit(5.0, 60)])]
    assert expected_times(wide, dict(tied)) == expected_times(wide, dict(reversed(tied)))
    # Of two meshes, the one with the least room for a size says what fits, by its own rows' growth.
    meshes = {one: [Fit(8.0, 100), Fit(2.0, 1000)], two: [Fit(4.0, 200), Fit(1.9, 1050)]}
    assert expected_times(four, meshes) == 1.9 * 1050 / 1150
    assert next_size(candidates, meshes) == eight and least_times(meshes[two]) == 1.9
    alike = {one: 100, two: 200, four: 400, eight: 800}
    assert settled(alike, 1000) == (eight, [one, eight])
    assert settled(alike, 250, one, two) == (two, [])


def test_a_larger_pools_first_burst_compiles_nothing_its_smaller_one_had():
    """Two prompts a step on devices that state their memory, over a pool that grows as they serve: the
    larger pool's programs are compiled behind the steps with the sizes the smaller one judged, so prompts
    that come together after it grew, and one alone, compile no step where they are served."""
    from process_support import compiled_on_this_thread

    from dew.inference.serving_caches import SHARED_PAGES_FROM
    from dew.training.ahead import stand_in_gpus

    capacity = 2 * SHARED_PAGES_FROM
    lone = task(Sampling(temperature=0.0), capacity=capacity)
    short = "3" * 40
    with stand_in_gpus(jax.devices()[:1], 1 << 40, share=1.0):
        server = Server.from_task(lone, slots=2, capacity=capacity, decode_steps=4)
        (pool,) = paged_rows(server).pages
        opened = pool.count
        for key in range(2):
            server.submit(str(key + 1) * 40, 4, key=key)
        server.run()
        for key in range(2):
            server.submit(str(key + 1) * (SHARED_PAGES_FROM - 8), 24, key=key)
        # Both rows seated, which hold the pool whole: its next size compiles behind the steps.
        while server._ahead is None:
            server.step()
        _, _, compiled_ahead = server._ahead
        compiled_ahead.result()
        server.run()
        assert pool.count > opened
        with compiled_on_this_thread() as compiled:
            tickets = []
            for keys in ((0, 1), (2,)):
                tickets += [server.submit(short, 4, key=key) for key in keys]
                server.run()
    assert not [name for name in compiled if "step" in name], compiled
    for key, ticket in enumerate(tickets):
        assert_same_draws(ticket.result(), lone(short, 4, key=key))


@pytest.mark.mesh(devices=2)
def test_a_prefill_mesh_counts_the_rows_it_is_lent_as_placed_there():
    """A piece that goes on, on a prefill mesh, over what its row holds: those slots reach the mesh once the
    step is admitted, so they count with what the step places and not with what the mesh holds already,
    though its copy of the weights has some the prefill never reads, more of them than the slots take."""
    from dew.inference.serving_kernel import AdmittedSize, Piece

    lone = task(Sampling(temperature=0.0), capacity=1024)
    unread = {"params": {**lone.variables["params"], "unread": jnp.zeros((1 << 22,), jnp.float32)}}
    server = Server.from_task(lone.bind(unread), slots=2, capacity=1024, chunk=64,
                              prefill_mesh=MeshSpec().build(jax.devices()[1:2]))
    (fresh, _), (going_on, _) = (server._terms(AdmittedSize(1, piece)) for piece in (
        Piece(64, 64), Piece(64, 1024, continues=True)))
    held = jax.tree_util.tree_leaves_with_path(allocated_cache(lone.model, lone.variables, 1))
    lent = sum(leaf.nbytes for path, leaf in held if leaf_name(path) in ("cached_key", "cached_value"))
    assert 0 < lent < 1 << 24
    assert going_on[1] - fresh[1] >= lent


@pytest.mark.mesh(devices=2)
def test_a_server_beside_a_prefill_mesh_admits_what_its_own_devices_have_room_for():
    """Four prompts at once on a prefill mesh with room for them all, beside devices with room to seat fewer:
    the rows the prefill hands back, and the step that seats them, are judged where they land, so a step
    admits as many as fit there and each request draws what it draws alone."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.training.ahead import stand_in_gpus

    lone = task(Sampling(temperature=0.0), capacity=1024)
    prompts = [str(1 + at) * 40 for at in range(4)]

    serving = functools.partial(beside_a_prefill_device, lone, slots=4)

    roomy = serving()
    one, four = (sum(roomy._terms(AdmittedSize(rows, Piece(64, 64)))[1]) for rows in (1, 4))
    assert one < four
    with stand_in_gpus(jax.devices()[:1], four - 1, share=1.0):
        server = serving()
        tickets = [server.submit(prompt, 4, key=key) for key, prompt in enumerate(prompts)]
        server.run()
    assert max(call.size.rows for call in server._calls.values() if call.size is not None) < 4
    for key, (ticket, prompt) in enumerate(zip(tickets, prompts, strict=True)):
        assert_same_draws(ticket.result(), lone(prompt, 4, key=key))


def test_a_cut_that_falls_in_a_block_ends_the_piece_before_it():
    """A piece cut to 64 tokens where a block of 200 begins at the 30th: it ends where the block begins and
    keeps the cut as the most it is padded to; from the block on, no shorter piece holds it than its 200; and
    a server's own `chunk` reads on past the block, as its pieces are planned."""
    from dew.inference.serving_room import cut_piece
    from dew.inference.serving_rows import piece_end

    ends = functools.partial(piece_end, 300, chunk=None, least=1, spans=[(30, 229)], kept=())
    whole, block = functools.partial(ends, 0), functools.partial(ends, 30)
    assert (cut_piece(whole, 0, whole(), 64), whole(cut=64)) == (64, 30)
    assert (cut_piece(block, 30, block(cut=64), 64), block(cut=200)) == (200, 230)
    assert piece_end(300, 0, chunk=64, least=1, spans=[(30, 229)], kept=()) == 230


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("meshed", [False, True], ids=["one device", "two devices"])
def test_a_prepared_server_compiles_nothing_wherever_its_requests_keys_lie(meshed):
    """A server prepared for its prompts, on one device or its rows split over two, whose requests come with
    keys on either device and with a seed, admitted together: none of its steps compiles, the program that
    makes an admission's keys among them, and each request draws by its own."""
    from process_support import compiled_while

    lone = task(Sampling(temperature=0.0), capacity=64)
    served = lone
    if meshed:
        with boxed(decoder_axes(lone.model)):
            served = lone.bind(place(lone.variables, MeshSpec().build(jax.devices()[:2]),
                                     Layout(min_shard=1, tolerance=1.0)))
    server = Server.from_task(served, slots=4, capacity=64)
    server.prepare([len(prompt) for prompt in PROMPTS[:3]])
    keys = [*(jax.device_put(jax.random.key(at), jax.devices()[at]) for at in range(2)), 2]
    with compiled_while(Server, "step") as compiled:
        tickets = [server.submit(prompt, 5, key=key) for key, prompt in zip(keys, PROMPTS[:3], strict=True)]
        server.run()
    assert not compiled, compiled
    for key, (ticket, prompt) in enumerate(zip(tickets, PROMPTS[:3], strict=True)):
        assert_same_draws(ticket.result(), lone(prompt, 5, key=key))


@pytest.mark.mesh(devices=3)
def test_a_reload_that_cannot_place_its_weights_leaves_the_server_on_those_it_had():
    """A reload whose copy on the prefill mesh fails to place (row 19428: the decoding mesh's weights were
    replaced before it) leaves both meshes on the weights they had: a row it found running, and requests
    after it admitted together as none was before, whose step is compiled and handed the weights then, draw
    what those weights draw; and the next reload serves the new ones."""
    from dew.inference.serving_apart import PrefillMesh

    class Full(PrefillMesh):
        """A prefill mesh with room for the weights it opens with alone."""

        opened = False

        def copied(self, variables):
            if self.opened:
                raise MemoryError("no room for a second copy")
            self.opened = True
            return super().copied(variables)

    lone = task(Sampling(temperature=0.0), capacity=64)
    # Weights of zero draw token 0 whatever they read, where a tied decoder's drawn ones repeat its last.
    new = lone.bind(jax.tree.map(jnp.zeros_like, lone.variables))
    mesh = MeshSpec(fsdp=2).build(jax.devices()[1:3])
    server = Server.from_task(lone, slots=4, capacity=64, prefill_mesh=mesh)
    running = server.submit(PROMPTS[0], 12, key=0)
    for _ in range(4):
        server.step()
    held, full = server._apart, Full(mesh, None, server.variables)
    assert held is not None
    server._apart = full
    with pytest.raises(MemoryError):
        server.reload(new.variables)
    server._apart = held
    after = [server.submit(prompt, 6, key=key) for key, prompt in enumerate(PROMPTS[1:3], 1)]
    server.run()
    assert_same_draws(running.result(), lone(PROMPTS[0], 12, key=0))
    for key, (ticket, prompt) in enumerate(zip(after, PROMPTS[1:3], strict=True), 1):
        assert_same_draws(ticket.result(), lone(prompt, 6, key=key))
    server.reload(new.variables)
    fresh = server.submit(PROMPTS[1], 6, key=1)
    server.run()
    assert_same_draws(fresh.result(), new(PROMPTS[1], 6, key=1))
    assert not np.array_equal(fresh.result().host().tokens, after[0].result().host().tokens)


def test_a_server_prepared_as_a_larger_pool_compiles_takes_that_pool():
    """`Server.prepare` as the pool's next size compiles behind the steps waits for that compile and takes it
    (row 19433: it compiled the same programs beside it, on some processes of a pool and not on others), and a
    prompt that grows the pool to it then draws what it draws alone, compiling no step."""
    from process_support import compiled_while

    lone, server, requests = long_rows(2)
    (pool,) = paged_rows(server).pages
    part = 2 * pool.count
    server._compile_ahead(part)
    assert server._ahead is not None
    _, _, ahead = server._ahead
    server.prepare([len(prompt) for prompt, _ in requests])
    assert server._ahead is None and server._ready[part] is ahead.result()
    with compiled_while(Server, "step") as compiled:
        tickets = [server.submit(prompt, budget, key=key) for key, (prompt, budget) in enumerate(requests)]
        server.run()
    assert not compiled, compiled
    for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, requests, strict=True)):
        assert_same_draws(ticket.result(), lone(prompt, budget, key=key))


def test_a_one_slot_hybrid_server_seats_the_request_behind_a_finished_rows_kept_state_at_once():
    """A one-slot server of a hybrid decoder keeping prefix states (`PagedKV(prefix_states=)`): its request of
    one page and a budget of one finishes, its slot held until its state at the page's end is kept; the step
    after keeps it and seats the request queued behind, which draws in that step's call (row 17726: the call
    ran first with no row, the request seated a step later)."""
    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV

    server = Server.from_task(hybrid_task(), slots=1, capacity=64,
                              cache=PagedKV(page_size=4, pages=8, prefix_cache=True, prefix_states=4))
    first = server.submit((1, 2, 3, 4), 1, key=0)
    second = server.submit((5, 6, 7), 4, key=1)
    server.step()
    server.step()
    assert first.done() and not second.running()
    server.step()
    assert second.running() and server.occupancy == 1
    server.run()
    assert second.result() is not None


def test_a_cancelled_prompt_rollout_withdraws_its_draw_from_dews_server():
    """A prompt rollout its scheduler cancels (`PromptSource.cancel`, as a lookahead batch drawn again at
    another count is, row 17628) withdraws its draw from Dew's own server (`NativeRolloutServer`), whose
    pages a rollout submitted after it then draws in: the server steps none of the cancelled draw's budget
    past its withdrawal, where the draw had run on unscored, holding them to its budget's end; a wait on the
    cancelled rollout, or on a draw cancelled on the server, ends."""
    from concurrent.futures import wait

    from dew.data.prompts import PromptRecord
    from dew.inference.rollouts import NativeRolloutServer
    from dew.objectives.rl.sessions import Status, Task
    from dew.objectives.rl.sources import PromptSource

    served = withdrawing_server(Sampling(temperature=0.0))
    server = NativeRolloutServer(served)
    source = PromptSource(server, lambda text, record: 0.0, decode=str, max_new_tokens=WITHDRAWN_BUDGET)
    cancelled, later = (Task(name, {"prompt": prompt, "record": PromptRecord()})
                        for name, prompt in (("cancelled", (1, 2, 3, 4, 5, 6, 7)), ("later", (9, 8))))
    try:
        rollouts = source.submit(cancelled, 1, version=0, key=jax.random.key(0))
        source.cancel(rollouts)
        (drawn,) = source.submit(later, 1, version=0, key=jax.random.key(1))
        # Drawn to its budget, no policy's EOS ending it.
        assert drawn.result().status is Status.TRUNCATED
        # A cancelled rollout's waiters, and a cancelled draw's, are told.
        draw = server.submit((1, 2, 3), WITHDRAWN_BUDGET, key=2)
        draw.cancel()
        assert not wait([*rollouts, draw], timeout=60).not_done
    finally:
        source.close()
        server.close()
    assert served.steps < 2 * WITHDRAWN_BUDGET, served.steps


def test_a_greedy_openai_request_takes_the_truncations_its_argmax_never_runs():
    """A greedy request (temperature 0) takes its argmax, which no top-k or min-p truncation moves, so an
    OpenAI completion takes a policy naming them and sends neither; a sampled request, which they would
    move, is refused, and so is a greedy one's repetition penalty, which moves its argmax. A policy recording
    its sampler's head (`Sampling.head`), which no remote engine or transformers generation config records,
    is refused by an OpenAI-compatible completion, an Ollama one and the config's export alike, before any
    request (row 17695: each dropped it)."""
    from openai import OpenAI

    from dew.inference.clients import OpenAICompletion, _ollama_budget
    from dew.interop.generation_config import generation_config_of

    headed = Sampling(temperature=0.0, head=4)
    with OpenAI(api_key="test") as client:
        completion = OpenAICompletion("a-model", client=client, provider="openai")
        fields = completion._parameters({"sampling": Sampling(temperature=0.0, top_k=5, min_p=0.1)})
        assert fields["temperature"] == 0.0 and not {"top_k", "min_p", "extra_body"} & fields.keys()
        for refused in (Sampling(temperature=1.0, top_k=5),
                        Sampling(temperature=0.0, repetition_penalty=1.2), headed):
            with pytest.raises(ValueError):
                completion._parameters({"sampling": refused})
    with pytest.raises(ValueError):
        _ollama_budget(None, 4, None, headed)
    with pytest.raises(ValueError):
        generation_config_of(headed)


def test_a_host_tier_keeps_a_digest_it_holds_in_the_slot_that_holds_it():
    """A host tier asked to keep a digest it holds already (a prefix recomputed after its page left the
    device) hands back the slot that holds it, kept most recently, so its two slots hold two entries:
    kept again, the second slot it took was never freed, and the next entry evicted the first (row 12173)."""
    from dew.inference.pages import HostTier

    tier = HostTier(2)
    first = tier.kept(b"a")
    assert tier.kept(b"a") == first
    tier.kept(b"b")
    assert b"a" in tier and b"b" in tier
    assert tier.kept(b"c") != tier.slot(b"b") and b"a" not in tier
    _check_b200_serving_preserves_split_pick()


def _check_server_from_task_reuses_tuned_lowering(model: CausalTransformer, params) -> Server:
    """Row 18968: verify `Server.from_task` lowers `_stepped` only while `tuning.reads_picks()` is active and
    compiles that settled lowering directly without discarding `tune(...)`."""
    from dew.nn.kernels import options as options_mod, tuning, tuning_run
    from dew.nn.kernels.templates import compiling

    seen_lowerings: list[tuple[bool, jax.stages.Lowered]] = []
    seen_compiled: list[jax.stages.Lowered] = []
    real_lowered_aside = options_mod.OuterProgram._lowered_aside
    real_compiled = compiling.compiled

    def spy_lowered_aside(self, args, kwargs, relowered):
        built = real_lowered_aside(self, args, kwargs, relowered)
        if self.called.endswith("._stepped"):
            seen_lowerings.append((tuning.reads_picks(), built[0]))
        return built

    def spy_compiled(lowered, *args, **kwargs):
        seen_compiled.append(lowered)
        return real_compiled(lowered, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tuning_run, "_on_its_tpu", lambda: True)
        mp.setattr(options_mod.OuterProgram, "_lowered_aside", spy_lowered_aside)
        mp.setattr(compiling, "compiled", spy_compiled)
        server = Server.from_task(TextGeneration(model, params, sampling=Sampling(temperature=0)),
                                  slots=8, capacity=32)
    assert seen_lowerings, "Server.from_task must lower _stepped"
    assert all(reading for reading, _ in seen_lowerings), seen_lowerings
    lowered_ids = {id(lowered) for _, lowered in seen_lowerings}
    compiled_stepped = [lo for lo in seen_compiled if id(lo) in lowered_ids]
    assert len(compiled_stepped) == len(seen_lowerings), (seen_lowerings, seen_compiled)
    return server


def _check_b200_serving_preserves_split_pick() -> None:
    """Row 18968: verify a stored B200 (`sm100`, 8 slots, 32768-tok BF16 cache, template decode)
    split-specific decode pick survives `resident_formats` and `OuterProgram.tuned_executable` without
    aliasing untuned `executable`."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.inference import serving_kernel
    from dew.nn.kernels import generation, tuning
    from dew.nn.kernels.templates import attention_decode

    model = CausalTransformer(vocab_size=128, emb_features=256, num_layers=1, num_heads=32, num_kv_heads=8,
                              head_dim=128, mlp_features=256, max_seq_len=32768, dtype="bfloat16")
    small = model.with_cache_capacity(32)
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16),
                          jax.jit(small.init)(jax.random.key(0), jnp.ones((1, 4), jnp.int32)))
    small_server = _check_server_from_task_reuses_tuned_lowering(small, params)

    mesh = Mesh(np.array(generation.compile_only_gpus("sm100")), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())
    place_gpu = functools.partial(
        jax.tree.map,
        lambda leaf: None if leaf is None else jax.ShapeDtypeStruct(
            leaf.shape, leaf.dtype, sharding=on_gpu),
        is_leaf=lambda leaf: leaf is None,
    )

    variables = place_gpu(small_server.variables)
    shapes = place_gpu(jax.eval_shape(functools.partial(
        serving_kernel.opened, model, pad_id=small_server.pad_id, slots=8, capacity=32768,
        plan=small_server.rows.placement.plan, impl=small_server.prng,
        types=small_server._admitted_types()), variables))
    shardings = serving_kernel.state_shardings(mesh, shapes)
    resident, carried = serving_kernel.split_donated(shapes)
    arguments = (model, variables, small_server.pad_id, small_server.rows.placement, 1, resident, carried,
                 None, small_server.transforms, small_server.stopping, small_server.grammar,
                 small_server.progress, small_server.sampling.head)

    with compiling_for("sm100", mesh), generation.chosen(decode="template"):
        target = generation.gpu_target()
        planned_calls: list[tuple[bool, attention_decode.Plan]] = []
        split_bindings: list[tuple] = []
        real_planned, real_stream_op = attention_decode.planned, attention_decode._stream_op

        def spy_planned(*args, **kwargs):
            out = real_planned(*args, **kwargs)
            if out[0] and "plain" in out[0]:
                planned_calls.append((tuning.reads_picks(), out[0]["plain"]))
            return out

        def spy_stream_op(*args, **kwargs):
            op, bound = real_stream_op(*args, **kwargs)
            if kwargs.get("splits", 1) > 1 and kwargs.get("partial"):
                split_bindings.append((kwargs["splits"], op, bound))
            return op, bound

        # Untuned compile captures the live B200 template decode binding (with RoPE query prologue + scale).
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(attention_decode, "planned", spy_planned)
            mp.setattr(attention_decode, "_stream_op", spy_stream_op)
            base_formats, _ = serving_kernel.resident_formats(
                model, variables, small_server.pad_id, small_server.rows.placement, 1, shapes, shardings,
                None, small_server.transforms, small_server.stopping, small_server.grammar,
                small_server.progress, small_server.sampling.head)
        assert planned_calls and planned_calls[-1][1].slices > 1, planned_calls
        walk = planned_calls[-1][1]
        op, bound = next((o, b) for s, o, b in reversed(split_bindings) if s == walk.slices)
        keyed = op.keyed(bound)
        pick = next(c for c in keyed.autotuning_configs
                    if op.pinnable(bound, op.completed(bound, c))
                    and op.streaming(bound, op.completed(bound, c), target) != walk.config)
        expected_tile = op.streaming(bound, op.completed(bound, pick), target)
        assert expected_tile != walk.config

        _check_b200_serving_tuned_and_local_dispatch(
            model, variables, small_server, shapes, shardings, arguments,
            base_formats, walk, op, keyed, pick, expected_tile, target,
            planned_calls, spy_planned)


def _check_b200_serving_tuned_and_local_dispatch(
    model, variables, small_server, shapes, shardings, arguments,
    base_formats, walk, op, keyed, pick, expected_tile, target,
    planned_calls, spy_planned,
) -> None:
    """Verify `TUNING_READS` appends after `NAMED_DECISIONS`, preserves `PriceContext`
    selector, and runs local-mesh `resident_formats(..., pooled=False)` and `Dispatched(..., read_picks=True)`
    with zero pool-wide collectives while honoring split-specific decode picks."""
    from test_tuning_store import _timed

    from dew import _cache, _coordination
    from dew.inference import serving_kernel
    from dew.nn.kernels import options as options_mod, tuning, tuning_run
    from dew.nn.kernels.options import compiler_options
    from dew.nn.kernels.templates import attention_decode

    assert not hasattr(tuning, "_READING")
    assert _cache.STATE_INDEX[_cache.TUNING_READS] > _cache.STATE_INDEX[_cache.NAMED_DECISIONS]
    untuned_ctx = options_mod.price_context()
    assert untuned_ctx is not None and ("dew_reading_picks", None) in untuned_ctx.selector
    kern_ctx = options_mod.kernel_context()
    assert kern_ctx is not None and ("dew_reading_picks", False) in kern_ctx.selector
    with tuning.reading():
        tuned_ctx = options_mod.price_context()
    assert tuned_ctx is not None and ("dew_reading_picks", True) in tuned_ctx.selector

    def forbid_collective(*_args, **_kwargs):
        raise AssertionError("local-mesh server or dispatched cache miss must not enter pool collective")

    prev_tunes = _cache.KERNEL_TUNES.get_global()
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(tuning_run, "_on_its_tpu", lambda: True)
            mp.setattr(_coordination, "agreed_same", forbid_collective)
            mp.setattr(_coordination, "agreed_values", forbid_collective)
            mp.setattr(_coordination, "from_every_process", forbid_collective)
            mp.setitem(op.get_autotuning_cache(target.device_kind), keyed.autotuning_cache_key,
                       tuning.Timings({pick: _timed(1.0)}))
            _cache.KERNEL_TUNES.set_global(prev_tunes + 1)
            mp.setattr(attention_decode, "planned", spy_planned)
            planned_calls.clear()
            formats, _ = serving_kernel.resident_formats(
                model, variables, small_server.pad_id, small_server.rows.placement, 1, shapes, shardings,
                None, small_server.transforms, small_server.stopping, small_server.grammar,
                small_server.progress, small_server.sampling.head, pooled=False)
            assert planned_calls and all(r and p.slices == walk.slices and p.config == expected_tile
                                         for r, p in planned_calls), planned_calls
            decode_program, _ = serving_kernel.decode_programs(formats, None, compiler_options())
            _cache.KERNEL_TUNES.set_global(prev_tunes + 2)
            planned_calls.clear()
            untuned_exe = serving_kernel.settled_executable(decode_program.executable, arguments)
            assert planned_calls and all((not r) and p.config == walk.config
                                         for r, p in planned_calls), planned_calls
            planned_calls.clear()
            with tuning.reading():
                tuned_cached = serving_kernel.settled_executable(decode_program.executable, arguments)
            assert tuned_cached[0] is not untuned_exe[0]
            assert planned_calls and all(r and p.slices == walk.slices and p.config == expected_tile
                                         for r, p in planned_calls), planned_calls
            planned_calls.clear()
            with tuning.reading():
                tuned_hit = serving_kernel.settled_executable(decode_program.executable, arguments)
            assert tuned_hit[0] is tuned_cached[0] and not planned_calls
            decode_program.released()
            _cache.KERNEL_TUNES.set_global(prev_tunes + 3)
            planned_calls.clear()
            disp = serving_kernel.Dispatched(decode_program, read_picks=True, pooled=False)
            mp.setattr(decode_program, "invoked", lambda exe, *_a, **_kw: exe)
            disp_exe = disp(*arguments)
            assert disp_exe is not untuned_exe[0]
            assert planned_calls and all(r and p.slices == walk.slices and p.config == expected_tile
                                         for r, p in planned_calls), planned_calls
            _check_pooled_tuning_dispatch(
                mp, small_server, decode_program, arguments, walk, expected_tile, planned_calls)
            assert formats == base_formats or formats is not None
    finally:
        tuning._SETTLED_PICKS.clear()
        _cache.KERNEL_TUNES.set_global(prev_tunes)


def _check_pooled_tuning_dispatch(
    mp, small_server, decode_program, arguments, walk, expected_tile, planned_calls,
) -> None:
    """Verify pooled tuning settlement on `Dispatched` and a server's own steps (row 19117), and
    two-pass settled-only discovery preventing rank-local pick divergence across `_agreed_reach`
    (row 19118)."""
    from dew import _coordination
    from dew.inference import serving, serving_kernel
    from dew.nn.kernels import tuning, tuning_run

    pooled_collectives: list[bool] = []
    real_tuned_compiled = tuning_run.tuned_compiled

    def spy_pooled_tuned(prog, *args, collective: bool = True, **kwargs):
        pooled_collectives.append(collective)
        return real_tuned_compiled(prog, *args, collective=False, **kwargs)

    mp.setattr(tuning_run, "tuned_compiled", spy_pooled_tuned)
    pooled_disp = serving_kernel.Dispatched(decode_program, read_picks=True, pooled=True)
    pooled_disp(*arguments)
    assert pooled_collectives == [True], pooled_collectives

    # One dispatcher serves every reach and count of passes a server's decoding step runs at, a server's over
    # several processes settling each beside its peers.
    def dispatch(over) -> list[tuple[bool, bool]]:
        return [(step.read_picks, step.pooled) for step in (over.decoding, over.admitting)]

    held, chosen_over = small_server._over, []

    def layout_chosen(*_arguments, pooled: bool, **_named):
        chosen_over.append(pooled)
        return held.formats, held.chosen

    assert dispatch(held) == [(True, False)] * 2
    with pytest.MonkeyPatch.context() as spanning:
        spanning.setattr(small_server, "pooled", True)
        spanning.setattr(serving, "resident_formats", layout_chosen)
        over = small_server._programs(held.model, small_server._shapes_over(held.model, held.weights),
                                      held.weights)
    assert dispatch(over) == [(True, True)] * 2 and chosen_over == [True], chosen_over

    tuning._SETTLED_PICKS.clear()
    mp.setattr(_coordination, "pool_size", lambda: 2)
    mp.setattr(_coordination, "agreed_same", lambda _phase, fn: fn())
    mp.setattr(_coordination, "agreed_values", lambda _phase, fn, _said: (v := fn(), [v, v]))
    mp.setattr(_coordination, "from_every_process", lambda val: [val, val])
    planned_calls.clear()
    tuning_run.tuned(lambda: decode_program.lower(*arguments), collective=True)
    assert len(planned_calls) >= 2, planned_calls
    assert planned_calls[0][1].config == walk.config
    assert planned_calls[-1][1].config == expected_tile

    # Row 19209: concurrent non-collective `KERNEL_TUNES` bumps do not force an extra pooled pass once
    # `_settle_step` agrees no settled pick changed.
    from dew import _cache

    passes_19209 = [0]

    def lower_with_side_bump():
        passes_19209[0] += 1
        _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)
        return decode_program.lower(*arguments)

    tuning_run.tuned(lower_with_side_bump, collective=True)
    assert passes_19209[0] == 1, passes_19209
    _check_pooled_spill_retry_agreement()


def _check_pooled_spill_retry_agreement() -> None:
    """Row 19211: a pooled compile's certification spill refusals are the pool's union before any rank
    relowers (`report._agreed_refusals`): a rank that already keeps a refusal, its own list empty, still
    retries the launch its peer reports spilling, resolved against the program both lowered at the config the
    peer names, one launch signature's two tiles told apart, its spill's roles as the peer's JSON held them,
    so no rank relowers alone or another tile; a refusal some process's program makes at no such launch is
    refused on every rank, the one resolving it too; a compile of one process keeps its own list."""
    from dew.nn.kernels.templates import report

    spilled, kept = ("pooled-launch-id", "cfg-b"), ("pooled-launch-id", "cfg-a")
    peer = [["pooled-launch-id", "cfg-b", "spill_kernel", ["consumer"]]]

    def pooled(peer_items, peer_unresolved=False):
        # The pool of this process and a peer: their refusals, then whether each resolved every one.
        return lambda local: [local, peer_items] if isinstance(local, list) else [local, peer_unresolved]

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(jax, "process_count", lambda: 2)
        patched.setattr(report, "_launches", lambda _program: {kept, spilled})
        agreed = report._agreed_refusals([], None, pooled(peer))
        alone = report._agreed_refusals([], None, None)
        with pytest.raises(RuntimeError):
            report._agreed_refusals([], None, pooled([["other-id", "cfg-b", "k", None]]))
        with pytest.raises(RuntimeError):
            report._agreed_refusals([], None, pooled(peer, peer_unresolved=True))
    assert agreed == [(spilled, ("spill_kernel", ("consumer",)))] and alone == [], (agreed, alone)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=4)
def test_a_chunked_server_over_row_groups_shares_pages_below_the_crossover():
    """A server sharing prompts' pages (`PagedKV(shared=True)`) whose prompts prefill in pieces (`chunk`)
    over a mesh's two row groups keeps its pages below the measured crossover (`SHARED_PAGES_FROM`), which is
    no choice for prompts in pieces (row 13539); each row draws what the task alone draws. A pool of named
    pages its groups cannot split whole (five over two) is refused by name, no page of it lost to the
    split."""
    from dew.inference.serving import PagedRows
    from dew.inference.serving_caches import SHARED_PAGES_FROM

    sampling = Sampling(temperature=0, eos_token_ids=EOS)
    lone = banked_task(sampling)
    alone = workload(lone)
    assert SHARED_PAGES_FROM > 128
    grouped = banked_task(sampling, devices=2)
    server, tickets = served_alongside(grouped, cache=PagedKV(shared=True), chunk=16)
    assert server.groups == 2 and isinstance(server.rows, PagedRows)
    with pytest.raises(ValueError):
        Server.from_task(grouped, slots=4, capacity=128, cache=PagedKV(page_size=4, pages=5))
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)
