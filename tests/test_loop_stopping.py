"""A looped decoder's stop over packed rows (`dew.nn.backbones.loop_stopping`): a row's exit gate pooling
each of its documents, and each later pass run over the documents still looping alone, each at its own slots,
repacked into the fewest rows of its device's (`compacted`)."""

import contextlib
import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from jax.sharding import AxisType
from test_loop import VOCAB, tiny

from dew.layout import coordinates
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.protocols import EXIT_PASSES, EXITS

ROWS, DOCUMENT = 4, 4
"""Each row packs two documents of `DOCUMENT` tokens: one at its first slots, one at its last."""


def _bucket(count: int, rows: int) -> int:
    """The least halving of `rows` that holds `count` rows, as a compacted pass runs them."""
    return min(size for size in (rows >> shift for shift in range(rows.bit_length())) if size >= count)


def _compacting(chances: np.ndarray, devices: int) -> tuple[float, int] | None:
    """A threshold at which a later pass over the documents of `chances` (`[rows, documents]`, their first
    pass's) not sure at it runs in fewer rows repacked than kept in their own, each device's rows a group,
    and the rows it runs: each group's first and last documents pairing in one row; None where no threshold
    does."""
    groups = np.split(np.arange(chances.shape[0]), devices)

    def widths(threshold: float) -> tuple[int, int]:
        unsure = chances < threshold
        repacked = max(_bucket(int(unsure[rows].sum(axis=0).max()), len(rows)) for rows in groups)
        kept = max(_bucket(int(unsure[rows].any(axis=1).sum()), len(rows)) for rows in groups)
        return devices * repacked, devices * kept

    middles = (float(low + high) / 2 for low, high in itertools.pairwise(np.sort(chances.ravel())))
    threshold = next((middle for middle in middles if widths(middle)[0] < widths(middle)[1]), None)
    return None if threshold is None else (threshold, widths(threshold)[0])


@pytest.mark.parametrize("layout", ["documents", "shared", "padded"],
                         ids=["positions by document", "positions shared", "right-padded"])
@pytest.mark.parametrize("devices", [pytest.param(1, id="one device"),
                                     pytest.param(2, id="two devices", marks=pytest.mark.mesh(devices=2))])
def test_a_packed_rows_documents_stop_apart_and_loop_on_in_fewer_rows(devices, layout):
    """A looped decoder whose exit gate pools each document of its packed rows (`Loop.exit_by='row'`, its
    documents' tokens deciding none of another's passes), scoring at a threshold: each later pass runs over
    the documents still looping alone, each at its own slots, a row's first document and another row's last
    sharing one row, within each device's rows (`loop_stopping.compacted`), in fewer rows than the rows still
    looping hold (row 17536: a row whose one document kept looping ran every pass over its every document);
    its logits those of the call running every pass over every row (one opening a collection beside the exit
    passes, `compactable`): its positions each document's own, or one `[S]` vector every row shares, kept by
    slot; or its rows padded on the right (`Coordinates.right_padded`), each row's last slot padding, its
    real tokens' logits."""
    from dew.mesh import DEFAULT_RULES
    from dew.training import MeshSpec

    loop = Loop(3, layers=(1, 3), step_norm=False, exit_gate=True, exit_by="row", exit_threshold=0.5)
    looped = tiny(num_layers=4, dtype="float32", loop=loop)
    ids = jnp.asarray(np.random.default_rng(0x17536).integers(0, VOCAB, (ROWS, 2 * DOCUMENT)), jnp.int32)
    segments = jnp.asarray([[1] * DOCUMENT + [2] * DOCUMENT] * ROWS)
    places = jnp.arange(2 * DOCUMENT) % DOCUMENT if layout == "shared" else None
    ends = 2 * DOCUMENT - (1 if layout == "padded" else 0)
    real = np.broadcast_to(np.arange(2 * DOCUMENT) < ends, ids.shape)
    padding = {"valid": jnp.asarray(real), "right_padded": True} if layout == "padded" else {}
    packed = coordinates(segments=segments, positions=places, max_segments=2, **padding)
    drawn = looped.init(jax.random.key(0), ids, coordinates=packed)
    gate = np.random.default_rng(0x17537).normal(0, 2.0, (looped.emb_features + 1,))
    variables = {**drawn, "params": {**drawn["params"], "early_exit_gate": {
        "kernel": jnp.asarray(gate[:-1, None], jnp.float32), "bias": jnp.asarray(gate[-1:], jnp.float32)}}}
    # Each document's chance to exit at its first pass, its tokens' alike.
    _, sown = looped.apply(variables, ids, coordinates=packed, mutable=[EXITS])
    first = np.asarray(sown[EXITS]["logits"][0], np.float64)[..., 0]
    assert np.array_equal(first[:, :DOCUMENT], np.repeat(first[:, :1], DOCUMENT, axis=1))
    compacting = _compacting(1 / (1 + np.exp(-first[:, ::DOCUMENT])), devices)
    assert compacting is not None, first
    threshold, expected = compacting
    looped = looped.clone(loop=dataclasses.replace(looped.loop, exit_threshold=threshold))
    mesh = MeshSpec(fsdp=devices).build(jax.devices()[:devices])

    def scored(opened):
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            return jax.jit(lambda values: looped.apply(values, ids, coordinates=packed,
                                                       mutable=opened))(variables)

    (logits, compacted), (whole, _) = scored([EXIT_PASSES]), scored([EXIT_PASSES, "intermediates"])
    (ran,) = compacted[EXIT_PASSES]["widths"]
    assert int(np.asarray(ran)[0]) == expected, (np.asarray(ran), expected)
    # A padding slot's state no output reads.
    np.testing.assert_array_equal(np.asarray(logits)[real], np.asarray(whole)[real])


ROUTED = {"a capacity": (Mixture(experts=4, top_k=2, capacity_factor=0.5), 2),
          "block routing": (Mixture(experts=4, top_k=1, routing_block=4, block_experts=1), 1)}
"""Each mixture a looped decoder's layers route by (`Mixture`), and the rows its compacted passes run over
the two documents still looping of `test_a_compacted_pass_routes_each_document_as_its_own_row_does`."""


@pytest.mark.parametrize("routed", list(ROUTED))
def test_a_compacted_pass_routes_each_document_as_its_own_row_does(routed):
    """A looped decoder of routed experts scoring packed rows under a threshold no document's gate reaches
    (`Loop.exit_by='row'`): one row's document at slots 1-3, another's at slots 4-7 but for a hole of padding
    at slot 5, the rest of their rows and two more rows padding. Its later passes run over the rows holding
    them alone (`compacted`), each planned within the pass it runs (no loop over the documents outside the
    switch skipping it, row 17631: a skipped pass planned its rows all the same), its logits those of the call
    running every pass over every row (`compactable`). Under a capacity, which bounds each expert's slots by
    the row's tokens routed before each (`moe.capacity_positions`), each row runs whole, two rows (row 17626:
    one row held both documents, the second admitted after the first's tokens); under block routing
    (`Mixture.routing_block`) the two share one row, each its block numbered again along it (row 17629: both
    numbered 1 in their own rows, their blocks chose their experts as one; and its review: the second's block
    across its hole, numbered as two runs, chose its experts as two)."""
    from jax.extend.core import jaxprs_in_params

    mixture, width = ROUTED[routed]
    loop = Loop(3, layers=(1, 3), step_norm=False, exit_gate=True, exit_by="row", exit_threshold=0.5)
    looped = tiny(num_layers=4, dtype="float32", loop=loop, mixture=mixture)
    segments = jnp.asarray([[1, 2, 2, 2, 3, 3, 3, 3], [1, 1, 1, 1, 2, 2, 2, 2]] + [[1] * 8] * 2)
    real = np.zeros(segments.shape, bool)
    real[0, 1:4] = real[1, [4, 6, 7]] = True
    packed = coordinates(segments=segments, valid=jnp.asarray(real), max_segments=3)
    ids = jnp.asarray(np.random.default_rng(0x17626).integers(0, VOCAB, real.shape), jnp.int32)
    drawn = looped.init(jax.random.key(0), ids, coordinates=packed)
    # A gate whose every document's chance of exiting rounds to none: each loops on through the last pass.
    variables = {**drawn, "params": {**drawn["params"], "early_exit_gate": {
        "kernel": jnp.zeros((looped.emb_features, 1)), "bias": jnp.full((1,), -20.0)}}}

    def scored(opened):
        return jax.jit(lambda values: looped.apply(values, ids, coordinates=packed, mutable=opened)).trace(
            variables)

    def unswitched(program, switched=False):
        # Each loop of the program (a plan's over its documents) outside every switch, a kernel's own apart.
        for equation in program.eqns:
            if equation.primitive.name == "while" and not switched:
                yield equation
            if equation.primitive.name == "pallas_call":
                continue
            for inner in jaxprs_in_params(equation.params):
                yield from unswitched(inner, switched or equation.primitive.name == "cond")

    traced = scored([EXIT_PASSES])
    (logits, compacted), (whole, _) = traced.lower().compile()(variables), scored(
        [EXIT_PASSES, "intermediates"]).lower().compile()(variables)
    (ran,) = compacted[EXIT_PASSES]["widths"]
    assert set(np.asarray(ran).tolist()) == {width}, np.asarray(ran)
    assert np.isfinite(np.asarray(logits)[real]).all()
    np.testing.assert_array_equal(np.asarray(logits)[real], np.asarray(whole)[real])
    assert not list(unswitched(traced.jaxpr.jaxpr))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("mode", ["custom explicit axis", "explicit data right padded block routed"])
def test_a_stops_rows_an_explicit_axis_places_loop_on_within_each_device(mode):
    """A looped decoder of two passes scoring whole rows (no packed documents) at a threshold leaving
    part of each device's rows unsure, placed on two devices by an Explicit axis no logical rule names
    (`PartitionSpec('tokens')` beside the rules' own axes, a mixed mesh) or by `MeshSpec(data=2,
    explicit=('data',))` with right-padded single-document rows and block routing (`exit_at='block'`):
    its later pass gathers the rows still looping within each device (`group_axes`, `Repack.gathered_rows`,
    `compacted`), runs them and scatters them back, narrowing the batch to each shard's looping rows; its
    logits and chosen passes match the call running every pass over every row (`compactable`)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES, MESH_AXES
    from dew.training import MeshSpec

    block_routed = mode == "explicit data right padded block routed"
    loop = Loop(2, layers=(1, 3), step_norm=False, exit_gate=True, exit_by="row",
                exit_at="block" if block_routed else "coda", exit_threshold=0.5)
    looped = tiny(num_layers=4, dtype="float32", loop=loop,
                  **({"mixture": ROUTED["block routing"][0]} if block_routed else {}))
    ids = jnp.asarray(np.random.default_rng(0x17632).integers(0, VOCAB, (ROWS, 2 * DOCUMENT)), jnp.int32)
    real = (np.arange(2 * DOCUMENT)[None, :] < np.asarray([2 * DOCUMENT - 1, 2 * DOCUMENT - 3,
                                                           2 * DOCUMENT - 2, 2 * DOCUMENT - 4])[:, None]
            if block_routed else np.ones((ROWS, 2 * DOCUMENT), bool))
    laid = coordinates(valid=jnp.asarray(real), right_padded=True) if block_routed else None
    drawn = nn.unbox(looped.init(jax.random.key(0), ids, coordinates=laid))
    gate = np.random.default_rng(0x17633).normal(0, 2.0, (looped.emb_features + 1,))
    variables = {**drawn, "params": {**drawn["params"], "early_exit_gate": {
        "kernel": jnp.asarray(gate[:-1, None], jnp.float32), "bias": jnp.asarray(gate[-1:], jnp.float32)}}}
    _, sown = looped.apply(variables, ids, coordinates=laid, mutable=[EXITS])
    chances = 1 / (1 + np.exp(-np.asarray(sown[EXITS]["logits"][0], np.float64)[:, 0, 0]))
    if block_routed:
        # Place one low-chance and one high-chance row on each data shard so both shards compact 2 -> 1.
        order = np.argsort(chances)
        arranged = np.asarray([order[0], order[3], order[1], order[2]])
        ids = ids[arranged]
        real = real[arranged]
        laid = coordinates(valid=jnp.asarray(real), right_padded=True)
        threshold = float((chances[order[1]] + chances[order[2]]) / 2)
        mesh = MeshSpec(explicit=("data",)).build(jax.devices()[:2])
        split = NamedSharding(mesh, PartitionSpec("data"))
    else:
        # The one row least sure of its first exit runs the second pass, the rest stop at the first.
        threshold = float(np.sort(chances)[:2].mean())
        mesh = jax.make_mesh((1,) * len(MESH_AXES) + (2,), (*MESH_AXES, "tokens"),
                             axis_types=(AxisType.Auto,) * len(MESH_AXES) + (AxisType.Explicit,),
                             devices=jax.devices()[:2])
        split = NamedSharding(mesh, PartitionSpec("tokens"))
    looped = looped.clone(loop=dataclasses.replace(loop, exit_threshold=threshold))
    placed = jax.device_put(ids, split)
    placed_laid = (None if laid is None else jax.tree.map(
        lambda leaf: jax.device_put(leaf, split) if jnp.shape(leaf) == ids.shape else leaf, laid))

    def scored(opened, *, with_mesh: bool = True):
        context = jax.set_mesh(mesh) if with_mesh else contextlib.nullcontext()
        with context, nn.logical_axis_rules(DEFAULT_RULES):
            return jax.jit(lambda values, ids, coords: looped.apply(
                values, ids, coordinates=coords, mutable=opened))(variables, placed, placed_laid)

    (logits, compacted), (whole, full_sown) = scored([EXIT_PASSES]), scored([EXIT_PASSES, "intermediates"])
    (ran,) = compacted[EXIT_PASSES]["widths"]
    assert np.asarray(ran).tolist() == [2], np.asarray(ran)
    np.testing.assert_array_equal(np.asarray(compacted[EXIT_PASSES]["chosen"][0])[real],
                                  np.asarray(full_sown[EXIT_PASSES]["chosen"][0])[real])
    np.testing.assert_array_equal(np.asarray(logits)[real], np.asarray(whole)[real])
    if block_routed:
        # Also verify a meshless Explicit call (no `jax.set_mesh`) resolves `group_axes` from the typed mesh,
        # and that `expert_dispatch` resolves an Explicit expert axis from the operand's typed mesh for both
        # `dispatch="auto"` and explicit `dispatch="exchange"`.
        meshless_logits, meshless_sown = scored([EXIT_PASSES], with_mesh=False)
        (meshless_ran,) = meshless_sown[EXIT_PASSES]["widths"]
        assert np.asarray(meshless_ran).tolist() == [2], np.asarray(meshless_ran)
        np.testing.assert_array_equal(np.asarray(meshless_sown[EXIT_PASSES]["chosen"][0])[real],
                                      np.asarray(full_sown[EXIT_PASSES]["chosen"][0])[real])
        np.testing.assert_array_equal(np.asarray(meshless_logits)[real], np.asarray(whole)[real])
        from dew.nn import moe as moe_mod
        from dew.telemetry.instrumentation import hlo_instructions

        ep_mesh = MeshSpec(expert=2, explicit=("expert",)).build(jax.devices()[:2])
        ep_tokens = jax.device_put(
            jnp.ones((2, 4, 8), jnp.float32), NamedSharding(ep_mesh, PartitionSpec("expert", None, None)))
        ep_indices = jax.device_put(
            jnp.asarray([[[0], [1], [2], [3]], [[3], [2], [1], [0]]], jnp.int32),
            NamedSharding(ep_mesh, PartitionSpec("expert", None, None)))
        ep_weights = jax.device_put(
            jnp.ones((4, 8, 8), jnp.float32), NamedSharding(ep_mesh, PartitionSpec("expert", None, None)))

        def project_ep(rows, groups, experts, params):
            del groups, experts, params
            return rows, ()

        for dispatch_mode in ("auto", "exchange"):
            def ep_call(x, routed, weights, *, mode=dispatch_mode):
                return moe_mod.expert_dispatch(
                    project_ep, x, routed, (weights,), (("experts", "embed", "embed"),), num_experts=4,
                    dispatch=mode, output_dtype=jnp.float32)

            with jax.set_mesh(ep_mesh), nn.logical_axis_rules(DEFAULT_RULES):
                ref_out, _ = jax.jit(ep_call)(ep_tokens, ep_indices, ep_weights)
            with nn.logical_axis_rules(DEFAULT_RULES):
                meshless_fn = jax.jit(ep_call)
                compiled_ep = meshless_fn.lower(ep_tokens, ep_indices, ep_weights).compile()
                got_out, _ = compiled_ep(ep_tokens, ep_indices, ep_weights)
            ep_ops = {inst.op for inst in hlo_instructions(compiled_ep).values()}
            assert ep_ops & {"all-to-all", "ragged-all-to-all"}, (dispatch_mode, ep_ops)
            np.testing.assert_array_equal(np.asarray(got_out), np.asarray(ref_out))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("call", ["packed", "right padded", "right padded and block routed",
                                  "whole rows right padded and block routed"])
def test_a_packed_stop_over_explicit_data_and_sequence_axes_plans_each_rows_documents_whole(call):
    """A looped decoder stopping over rows placed on an Explicit data axis of two and an Explicit sequence
    axis of two (`PartitionSpec('data', 'sequence')`), at a threshold leaving some documents or whole rows
    looping: its later pass plans each row's documents whole (`repacked`) or gathers whole rows in place
    (`Repack.gathered_rows`) preserving slot placement, running in fewer rows than held, and its logits and
    chosen passes match the call running every pass over every row at every real token; including
    right-padded rows (`Coordinates.right_padded`) and block routing (`Mixture.routing_block`)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES, MESH_AXES

    whole_rows = call.startswith("whole rows")
    loop = Loop(2, layers=(1, 3), step_norm=False, exit_gate=True,
                exit_by="row" if whole_rows else "token",
                exit_at="block" if whole_rows else "coda", exit_threshold=0.5)
    looped = tiny(num_layers=4, dtype="float32", loop=loop,
                  **({"mixture": ROUTED["block routing"][0]} if "block routed" in call else {}))
    if whole_rows:
        ids = jnp.asarray(np.random.default_rng(0x17951).integers(0, VOCAB, (ROWS, 2 * DOCUMENT)), jnp.int32)
        real = jnp.asarray(np.arange(2 * DOCUMENT)[None, :] < np.asarray(
            [2 * DOCUMENT - 1, 2 * DOCUMENT - 3, 2 * DOCUMENT - 2, 2 * DOCUMENT - 4])[:, None])
        packed = coordinates(valid=real, right_padded=True)
    else:
        # Each data-axis group's two rows hold its two documents in either order, so the one whose first pass
        # is less sure loops on at disjoint slots of its rows: they repack into one row.
        first, second = np.random.default_rng(0x17681).integers(0, VOCAB, (2, ROWS // 2, DOCUMENT))
        ids = jnp.asarray(np.stack([np.concatenate(pair, axis=-1)
                                    for pair in ((first, second), (second, first))],
                                   axis=1).reshape(ROWS, 2 * DOCUMENT), jnp.int32)
        segments = jnp.asarray([[1] * DOCUMENT + [2] * DOCUMENT] * ROWS, jnp.int32)
        padded = call.startswith("right padded")
        real = jnp.broadcast_to(jnp.arange(2 * DOCUMENT) % DOCUMENT < DOCUMENT - padded, ids.shape)
        padding = {"valid": real, "right_padded": True} if padded else {}
        packed = coordinates(segments=segments, max_segments=2, **padding)
    drawn = nn.unbox(looped.init(jax.random.key(0), ids, coordinates=packed))
    gate = np.random.default_rng(0x17682).normal(0, 2.0, (looped.emb_features + 1,))
    variables = {**drawn, "params": {**drawn["params"], "early_exit_gate": {
        "kernel": jnp.asarray(gate[:-1, None], jnp.float32), "bias": jnp.asarray(gate[-1:], jnp.float32)}}}
    _, sown = looped.apply(variables, ids, coordinates=packed, mutable=[EXITS])
    chances = 1 / (1 + np.exp(-np.asarray(sown[EXITS]["logits"][0], np.float64)[..., 0]))
    if whole_rows:
        order = np.argsort(chances[:, 0])
        arranged = np.asarray([order[0], order[3], order[1], order[2]])
        ids, real = ids[arranged], real[arranged]
        packed = coordinates(valid=real, right_padded=True)
        threshold, expected = float((chances[order[1], 0] + chances[order[2], 0]) / 2), 2
    else:
        # A document loops on while any real token is unsure: its least chance to exit on pass one.
        least = np.where(np.asarray(real), chances, np.inf).reshape(ROWS, 2, DOCUMENT).min(axis=-1)
        compacting = _compacting(least, 2)
        assert compacting is not None, least
        threshold, expected = compacting
    looped = looped.clone(loop=dataclasses.replace(loop, exit_threshold=threshold))
    explicit = {"data", "sequence"}
    mesh = jax.make_mesh(tuple(2 if axis in explicit else 1 for axis in MESH_AXES), MESH_AXES,
                         axis_types=tuple(AxisType.Explicit if axis in explicit else AxisType.Auto
                                          for axis in MESH_AXES), devices=jax.devices()[:4])
    split = NamedSharding(mesh, PartitionSpec("data", "sequence"))
    # Each row's coordinates laid out as its tokens are, their rows over the data axis and slots over the
    # sequence axis.
    placed = jax.device_put(ids, split)
    laid = jax.tree.map(lambda leaf: jax.device_put(leaf, split) if jnp.shape(leaf) == ids.shape else leaf,
                        packed)

    def scored(opened):
        def call(values, ids, laid):
            return looped.apply(values, ids, coordinates=laid, mutable=opened)
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            return jax.jit(call)(variables, placed, laid)

    (logits, compacted), (whole, full_sown) = scored([EXIT_PASSES]), scored([EXIT_PASSES, "intermediates"])
    (ran,) = compacted[EXIT_PASSES]["widths"]
    assert int(np.asarray(ran)[0]) == expected, (np.asarray(ran), expected)
    np.testing.assert_array_equal(np.asarray(compacted[EXIT_PASSES]["chosen"][0])[np.asarray(real)],
                                  np.asarray(full_sown[EXIT_PASSES]["chosen"][0])[np.asarray(real)])
    # A padding slot's state no output reads.
    np.testing.assert_array_equal(np.asarray(logits)[np.asarray(real)], np.asarray(whole)[np.asarray(real)])
    if whole_rows:
        _check_whole_row_compaction_sm103_hlo()


class _WholeRowCompacted(nn.Module):
    """Minimal Flax module exercising whole-row `compacted` gather and scatter over an Explicit split,
    consuming both gathered activations and gathered `blocks`/`valid` metadata in the returned output."""

    @nn.compact
    def __call__(self, x, looping, blocks, valid):
        from dew.nn.backbones.loop_stopping import compacted, repacked
        from dew.nn.inputs import AttentionMetadata

        plan = repacked(looping, None, 1, ("data",))
        laid = coordinates(valid=valid, right_padded=True)
        meta = AttentionMetadata(coordinates=laid, blocks=blocks)

        def body(_m, carry, ops):
            _, held_meta = ops
            assert held_meta.blocks is not None and held_meta.coordinates is not None
            assert held_meta.coordinates.valid is not None
            scale = jnp.where(held_meta.coordinates.valid, held_meta.blocks.astype(carry.dtype), 0.0)
            return carry + scale[..., None], None

        return compacted(body, self, x, (x, meta), plan, x.shape[1])[0]


def _compaction_branch_ops(exe) -> list[tuple[int, int]]:
    """Return `(all_gathers, pallas_calls)` for each branch of the inner compaction `conditional`."""
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import hlo_module

    mod = hlo_module(exe)
    assert mod is not None
    by_comp: dict[str, list[hlo.Instruction]] = {}
    for inst in hlo.instructions(mod):
        by_comp.setdefault(inst.computation, []).append(inst)

    def subtree_ops(comp_name: str) -> tuple[int, int]:
        ag = pallas = 0
        seen: set[str] = set()
        stack = [comp_name]
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            for inst in by_comp.get(name, ()):
                if inst.opcode == "all-gather":
                    ag += 1
                elif inst.opcode == "custom-call" and inst.custom_call_target == "mosaic_gpu_v2":
                    pallas += 1
                stack.extend(inst.called)
        return ag, pallas

    for insts in by_comp.values():
        for inst in insts:
            if inst.opcode == "conditional" and len(inst.called) == 2:
                counts = [subtree_ops(branch) for branch in inst.called]
                if all(pallas > 0 for _, pallas in counts):
                    return counts
    raise AssertionError("no compacted two-branch conditional executing fused kernels found in HLO")


def _check_compaction_in_bounds_jaxpr(b300_mesh, x_spec, looping_spec, blocks_spec) -> None:
    """Whole-row and packed `_blocks_repacked` (`_ranked_keys`), `Stopping.repacked` (`document_any`,
    `repacked`), `document_mean`, `Repack.gathered`, and `compacted` write-back all use explicit non-wrapping
    in-bounds indexing (`PROMISE_IN_BOUNDS` or `FILL_OR_DROP` for positive drop sentinels) with no
    upper-bound clamp on write-back (rows 18030, 18041)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn import programs as dew_programs
    from dew.nn.backbones import loop_stopping as ls
    from dew.nn.inputs import AttentionMetadata

    in_bounds = jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS
    drop = jax.lax.GatherScatterMode.FILL_OR_DROP
    scatter_prims = (jax.lax.scatter_p, jax.lax.scatter_add_p, jax.lax.scatter_max_p)
    sharded_plan = NamedSharding(b300_mesh, PartitionSpec("data", None, None))
    heads_spec = jax.ShapeDtypeStruct(
        looping_spec.shape, jnp.int32, sharding=NamedSharding(b300_mesh, PartitionSpec("data", None)))
    passes_spec = jax.ShapeDtypeStruct(
        (2, *x_spec.shape), x_spec.dtype,
        sharding=NamedSharding(b300_mesh, PartitionSpec(None, "data", "sequence", None)))

    def sharded(plan: ls.Repack) -> ls.Repack:
        return plan._replace(
            source=jax.ShapeDtypeStruct(plan.source.shape, plan.source.dtype, sharding=sharded_plan),
            placed=jax.ShapeDtypeStruct(plan.placed.shape, plan.placed.dtype, sharding=sharded_plan))

    class _CompactedWriteback(nn.Module):
        @nn.compact
        def __call__(self, x, plan):
            return ls.compacted(lambda _m, carry, _ops: (carry, None), self, x, (), plan, x.shape[1])[0]

    class _ComposedWriteback(nn.Module):
        @nn.compact
        def __call__(self, x, real, exited, segments, blocks):
            stop = ls.Stopping(ls.RowStop(lambda _e: exited, frozenset({1})), steps=2, real=real,
                               heads=ls.run_heads(segments), cap=2, axes=("data",))
            stop.exited = exited
            laid = AttentionMetadata(blocks=blocks)
            return ls.compacted(
                lambda _m, carry, ops: (carry + ops[0].blocks.astype(carry.dtype)[..., None], None),
                self, x, (laid,), stop.repacked(), x.shape[1],
            )[0]

    with jax.set_mesh(b300_mesh):
        plan_spec = sharded(jax.eval_shape(lambda lp: ls.repacked(lp, None, 1, ("data",)), looping_spec))
        doc_plan = sharded(jax.eval_shape(
            lambda lp, hd: ls.repacked(lp, hd, 2, ("data",)), looping_spec, heads_spec))
        blk_jaxpr = jax.make_jaxpr(lambda b, p: ls._blocks_repacked(b, p, 1))(blocks_spec, plan_spec).jaxpr
        composed_jaxpr = jax.make_jaxpr(
            lambda x, r, e, s, b: _ComposedWriteback().apply({}, x, r, e, s, b)
        )(x_spec, looping_spec, looping_spec, blocks_spec, blocks_spec).jaxpr
        siblings = (
            ("document_any", jax.make_jaxpr(ls.document_any)(looping_spec, heads_spec).jaxpr, (drop,)),
            ("document_mean", jax.make_jaxpr(ls.document_mean)(x_spec, looping_spec, heads_spec).jaxpr,
             (in_bounds,)),
            ("document_mean_4d", jax.make_jaxpr(ls.document_mean)(
                passes_spec, looping_spec, heads_spec).jaxpr, (in_bounds,)),
            ("packed_blocks", jax.make_jaxpr(lambda b, p: ls._blocks_repacked(b, p, 1))(
                blocks_spec, doc_plan).jaxpr, (in_bounds,)),
        )
        doc_gather_jaxpr = jax.make_jaxpr(lambda x, p: p.gathered(x, 1))(x_spec, doc_plan).jaxpr
        compacted_jaxprs = (
            ("doc_compacted", jax.make_jaxpr(
                lambda x, s, pl, u, hd: _CompactedWriteback().apply({}, x, ls.Repack(s, pl, u, hd, 2))
            )(x_spec, doc_plan.source, doc_plan.placed, doc_plan.used, doc_plan.heads).jaxpr),
            ("row_compacted", jax.make_jaxpr(
                lambda x, s, pl, u: _CompactedWriteback().apply({}, x, ls.Repack(s, pl, u, None, 1))
            )(x_spec, plan_spec.source, plan_spec.placed, plan_spec.used).jaxpr),
        )

    blk_prims = {eqn.primitive for eqn in blk_jaxpr.eqns}
    assert not (blk_prims & {jax.lax.max_p, jax.lax.ge_p, jax.lax.lt_p, jax.lax.select_n_p, jax.lax.add_p})
    blk_gathers = [eqn for eqn in blk_jaxpr.eqns if eqn.primitive is jax.lax.gather_p]
    assert blk_gathers and all(eqn.params["mode"] == in_bounds for eqn in blk_gathers), blk_gathers
    assert not ({eqn.primitive for eqn in doc_gather_jaxpr.eqns}
                & {jax.lax.lt_p, jax.lax.select_n_p, jax.lax.add_p})

    for label, jaxpr, allowed in siblings:
        eqns = list(dew_programs.equations(jaxpr))
        assert not any(eqn.primitive is jax.lax.lt_p for eqn in eqns), (label, eqns)
        gathers = [eqn for eqn in eqns if eqn.primitive is jax.lax.gather_p]
        scatters = [eqn for eqn in eqns if eqn.primitive in scatter_prims]
        assert gathers and all(eqn.params["mode"] == in_bounds for eqn in gathers), (label, gathers)
        assert scatters and all(eqn.params["mode"] in allowed for eqn in scatters), (label, scatters)

    composed_eqns = list(dew_programs.equations(composed_jaxpr))
    composed_gathers = [eqn for eqn in composed_eqns if eqn.primitive is jax.lax.gather_p
                        and not eqn.params.get("unique_indices")]
    composed_scatters = [eqn for eqn in composed_eqns if eqn.primitive in scatter_prims]
    assert composed_gathers and all(
        eqn.params["mode"] == in_bounds for eqn in composed_gathers), composed_gathers
    assert composed_scatters and all(
        eqn.params["mode"] in (in_bounds, drop) for eqn in composed_scatters), composed_scatters
    assert any(eqn.params["mode"] == drop for eqn in composed_scatters), composed_scatters
    loop_eqns = [eqn for eqn in composed_eqns if eqn.primitive is jax.lax.while_p]
    assert loop_eqns
    for loop_eqn in loop_eqns:
        assert jax.lax.lt_p not in {
            eqn.primitive for eqn in dew_programs.equations(loop_eqn.params["body_jaxpr"].jaxpr)}

    for label, jaxpr in compacted_jaxprs:
        eqns = list(dew_programs.equations(jaxpr))
        array_gathers = [eqn for eqn in eqns if eqn.primitive is jax.lax.gather_p
                         and not eqn.params.get("unique_indices")]
        assert array_gathers and all(
            eqn.params["mode"] == in_bounds for eqn in array_gathers), (label, array_gathers)
        assert not any(eqn.primitive in (jax.lax.min_p, jax.lax.lt_p) for eqn in eqns), (label, eqns)


def _check_whole_row_compaction_sm103_hlo() -> None:
    """Compile whole-row compaction over Explicit `('data', 'sequence')` on `sm103` and verify zero
    all-gathers from whole-row gather/scatter plus branch-matched communication and spill-free fused
    `dew_gmm` execution on the full block-routed right-padded model."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.distributed.placement import unboxed
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import assembled, refusals
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec

    b300_mesh = MeshSpec(sequence=2, explicit=("data", "sequence")).build(
        compile_only_gpus("sm103", 4))
    split_2d = NamedSharding(b300_mesh, PartitionSpec("data", "sequence"))
    split_3d = NamedSharding(b300_mesh, PartitionSpec("data", "sequence", None))

    x_spec = jax.ShapeDtypeStruct((ROWS, 2 * DOCUMENT, 128), jnp.bfloat16, sharding=split_3d)
    looping_spec = jax.ShapeDtypeStruct((ROWS, 2 * DOCUMENT), jnp.bool_, sharding=split_2d)
    blocks_spec = jax.ShapeDtypeStruct((ROWS, 2 * DOCUMENT), jnp.int32, sharding=split_2d)
    valid_spec = jax.ShapeDtypeStruct((ROWS, 2 * DOCUMENT), jnp.bool_, sharding=split_2d)
    with compiling_for("sm103", b300_mesh), jax.set_mesh(b300_mesh), refusals.scope():
        compact_exe = jax.jit(lambda x, lp, blk, val: _WholeRowCompacted().apply({}, x, lp, blk, val)).lower(
            x_spec, looping_spec, blocks_spec, valid_spec).compile()
        assert not refusals.misses()
    compact_ag = [name for name, inst in hlo_instructions(compact_exe).items() if inst.op == "all-gather"]
    assert not compact_ag, compact_ag
    _check_compaction_in_bounds_jaxpr(b300_mesh, x_spec, looping_spec, blocks_spec)

    b300_loop = Loop(2, layers=(1, 3), step_norm=False, exit_gate=True, exit_by="row", exit_at="block",
                     exit_threshold=0.5)
    b300_mix = Mixture(experts=4, top_k=1, routing_block=4, block_experts=1, expert_features=128)
    b300_model = tiny(num_layers=4, emb_features=128, mlp_features=256, num_heads=2, head_dim=64,
                      max_seq_len=128, dtype="bfloat16", loop=b300_loop, mixture=b300_mix)
    ids_spec = jax.ShapeDtypeStruct((ROWS, 128), jnp.int32, sharding=split_2d)
    val_spec = jax.ShapeDtypeStruct((ROWS, 128), jnp.bool_, sharding=split_2d)
    replicated = NamedSharding(b300_mesh, PartitionSpec())

    def init_call(key, ids, val):
        return b300_model.init(key, ids, coordinates=coordinates(valid=val, right_padded=True))

    def apply_call(values, ids, val):
        return b300_model.apply(values, ids, coordinates=coordinates(valid=val, right_padded=True),
                                mutable=[EXIT_PASSES])

    with compiling_for("sm103", b300_mesh), jax.set_mesh(b300_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        raw_specs = unboxed(jax.eval_shape(init_call, jax.eval_shape(jax.random.key, 0), ids_spec, val_spec))
        var_specs = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=replicated),
                                 raw_specs)
        with refusals.scope():
            compacted_exe = jax.jit(apply_call).lower(var_specs, ids_spec, val_spec).compile()
            assert not refusals.misses()
    (full_ag, full_pallas), (narrow_ag, narrow_pallas) = _compaction_branch_ops(compacted_exe)
    assert narrow_ag <= full_ag, ((full_ag, full_pallas), (narrow_ag, narrow_pallas))
    assert narrow_pallas == full_pallas and narrow_pallas > 0, (full_pallas, narrow_pallas)
    binaries = assembled.binaries(compacted_exe)
    assert any("dew_gmm" in b.kernel for b in binaries), binaries
    assert not any(b.spills or b.frame for b in binaries), binaries


def test_a_stops_documents_repack_into_the_fewest_rows_their_slots_allow():
    """A compacted pass's plan (`loop_stopping.repacked`): documents of four rows at slots [0, 2), [2, 4),
    [4, 6) and [5, 7), at most two a source row, repack into two rows, each pair of disjoint documents one
    row whatever the source rows held, the least rows their overlap at one slot allows (row 17536's review:
    the source rows' bound on documents forced a third and fourth); rows each their one unit (no documents)
    keep their rows whole, those still looping alone."""
    from dew.nn.backbones.loop_stopping import repacked

    length = 8
    spans = [(0, 2), (2, 4), (4, 6), (5, 7)]
    looping = np.zeros((4, length), bool)
    heads = np.broadcast_to(np.arange(length), (4, length)).copy()
    for row, (start, end) in enumerate(spans):
        looping[row, start:end] = True
        heads[row, start:end] = start
        heads[row, end:] = end
    plan = repacked(jnp.asarray(looping), jnp.asarray(heads, jnp.int32), 2)
    assert int(plan.used) == 2
    placed = np.asarray(plan.placed)[0]
    # Each document in one compacted row, the two overlapping at slot 5 in two.
    taken = [int(placed[row, start]) for row, (start, _) in enumerate(spans)]
    assert set(taken) == {0, 1} and taken[2] != taken[3], taken
    rows = repacked(jnp.asarray(np.array([[False] * length, [True] * length] * 2)), None, 1)
    assert int(rows.used) == 2
    assert set(np.asarray(rows.source)[0, :2, 0].tolist()) == {1, 3}


@pytest.mark.parametrize("padded", [False, True], ids=["unpadded", "right-padded"])
def test_a_compacted_rows_layout_bounds_the_runs_its_documents_lay_out(padded):
    """A compacted pass's layout (`loop_stopping.repacked`, `Repack.fitted`): two rows of 32 documents of four
    slots, the first 16 of one and the last 16 of the other still looping, repack end to end into one row of
    32 runs (33 where the call pads its rows on the right, the last document's padding a run of its own),
    laid out within a fused packed attention's 64 (`attention_kernels.FLASH_PACKED_SEGMENTS`). Four rows of
    160 slots, each of 41 documents at most, one row's 40 two-slot documents looping on its first 80 slots
    and another's on its last 80: one compacted row of 80 runs, laid out to its slots; FlashAttention named
    (`generation.chosen`), whose packed sequences hold 64, two compacted rows each within them, where the
    pass ran every row (row 17536's review)."""
    from dew.nn.attention_kernels import FLASH_PACKED_SEGMENTS
    from dew.nn.backbones.loop_stopping import repacked
    from dew.nn.kernels import generation

    slots = jnp.arange(128)
    heads = jnp.broadcast_to(slots // 4 * 4, (2, 128)).astype(jnp.int32)
    trimmed = jnp.stack([slots >= 0, slots < 127]) if padded else None
    fused = repacked(jnp.stack([slots < 64, slots >= 64]), heads, 32, trimmed=trimmed)
    assert int(fused.used) == 1 and int(fused.runs(trimmed)) == 32 + padded
    assert fused.capacities[int(fused.fitted)] == FLASH_PACKED_SEGMENTS

    slots = jnp.arange(160)
    halves = (slots < 80, slots >= 80)
    # Each half's 40 documents of two slots, the other half one document.
    heads = jnp.stack([jnp.where(half, slots // 2 * 2, jnp.where(slots < 80, 0, 80)) for half in halves]
                      + [jnp.zeros(160, jnp.int32)] * 2).astype(jnp.int32)
    looping = jnp.stack([*halves, slots < 0, slots < 0])

    def plan(**named):
        with generation.chosen(**named):
            return repacked(looping, heads, 41)

    wide, flash = plan(), plan(attention="flash")
    assert int(wide.used) == 1 and wide.capacities[int(wide.fitted)] == 160
    assert int(flash.used) == 2 and int(flash.bucket) == 1
    assert int(flash.runs(None)) <= FLASH_PACKED_SEGMENTS == flash.capacities[int(flash.fitted)]


@pytest.mark.parametrize(("kind", "rows"), [
    pytest.param(AxisType.Auto, 32, id="two H100s a data axis the rules name splits"),
    pytest.param(AxisType.Explicit, 32, id="two devices an Explicit axis no rule names places",
                 marks=pytest.mark.mesh(devices=2)),
    pytest.param(None, 2, id="two rows an Explicit axis places beside an Auto data axis",
                 marks=pytest.mark.mesh(devices=4)),
    pytest.param(None, 4, id="four rows an Explicit axis and an Auto data axis split",
                 marks=pytest.mark.mesh(devices=4))])
def test_a_compacted_passes_plan_places_each_devices_documents_on_that_device_alone(kind, rows):
    """A compacted pass's plan (`loop_stopping.repacked`) of packed rows split over two H100s' data axis the
    logical rules name (sm90, compile-only), over two devices by an Explicit axis none names
    (`PartitionSpec('tokens')`), or over four devices by that Explicit axis and an Auto data axis of two
    (`kind` None), each device's rows a group (`group_axes`, by where its rows are placed; row 17632: rows an
    Explicit axis no rule names placed were planned as one group, their documents moved across the devices;
    row 17659: two rows on the Explicit axis, which leaves a device one row for the data axis to split, were
    planned as one group, the rows' whole count split unevenly over both axes): compiled, its placement loop
    over a group's documents holds no collective, each device placing its own documents, its one collective
    the rows and runs every group's plan holds at most (row 17536's review: a loop over every group's
    documents at once agreed on its condition across the devices at each document placed)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.nn.backbones.loop_stopping import group_axes, repacked, run_heads
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective

    length, grouped = 136, []

    def plan(looping, segments):
        grouped.append(group_axes(looping))
        made = repacked(looping, run_heads(segments), 2, grouped[-1])
        return made.used, made.fitted, made.source

    if kind is AxisType.Auto:
        arguments = (jax.ShapeDtypeStruct((rows, length), bool),
                     jax.ShapeDtypeStruct((rows, length), jnp.int32))
        expected = Expected((("data", 2),), (PartitionSpec("data"),) * 2, frozenset())
        compiled = lowered_for(plan, arguments, "sm90", expected).compile()
    else:
        mesh = (Mesh(np.array(jax.devices()[:2]), ("tokens",), axis_types=(kind,)) if kind is not None
                else Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("data", "tokens"),
                          axis_types=(AxisType.Auto, AxisType.Explicit)))
        split = NamedSharding(mesh, PartitionSpec("tokens"))
        arguments = (jax.ShapeDtypeStruct((rows, length), bool, sharding=split),
                     jax.ShapeDtypeStruct((rows, length), jnp.int32, sharding=split))
        with jax.set_mesh(mesh):
            compiled = jax.jit(plan).trace(*arguments).lower().compile()
    # The axes each device's rows are its own by: the Explicit axis, and the Auto one where the rows it leaves
    # a device split over it.
    mixed = ("tokens", "data") if rows == 4 else ("tokens",)
    assert grouped == [{AxisType.Auto: ("data",), AxisType.Explicit: ("tokens",), None: mixed}[kind]], grouped
    # Each collective run once a call: none within a loop over the documents (`HloInstruction.runs`).
    runs = [each.runs for each in hlo_instructions(compiled).values() if collective(each.op)]
    assert runs and all(count == 1 for count in runs), runs


def test_a_plan_running_rows_whole_reads_each_rows_tokens_and_blocks_as_they_stand():
    """A stop whose passes run each row still looping whole (`Stopping.whole_rows`: a capacity's mixture),
    over four packed rows: its plan (`Stopping.repacked`) takes the rows holding a real token not stopped
    first, in their order, from those tokens as they lie, no document of a slot found (row 17665: a scatter
    and a gather of every token found each slot's document for a plan reading its row's alone); and a block
    router's blocks (`_blocks_repacked`) over its compacted rows are each row's as it numbered them, no row's
    slots sorted (row 17661: numbered again, by a sort of every row's slots, to the same numbers)."""
    from jax.extend.core import jaxprs_in_params

    from dew.nn.backbones.loop_stopping import RowStop, Stopping, _blocks_repacked, run_heads

    segments = jnp.asarray([[1, 1, 2, 2, 0, 0], [1, 1, 1, 0, 0, 0], [1, 2, 3, 3, 3, 0], [1, 1, 1, 1, 1, 1]])
    # Row 0 and row 3 stopped; row 1 not; row 2's first document alone stopped.
    exited = jnp.asarray([[1, 1, 1, 1, 0, 0], [0] * 6, [1, 0, 0, 0, 0, 0], [1] * 6], bool)
    blocks = jnp.asarray([[0, 0, 1, 1, -1, -1], [0, 0, 1, -1, -1, -1], [0, 0, 1, 1, 2, -1],
                          [0, 0, 1, 1, 2, 2]])

    def planned(real, exited, blocks):
        stopping = Stopping(RowStop(lambda exits: exits[-1].states, frozenset({1})), 3, real,
                            run_heads(segments), cap=3, whole_rows=True)
        stopping.exited = exited
        plan = stopping.repacked()
        return plan.source, plan.placed, plan.used, _blocks_repacked(blocks, plan, 2)

    def along_slots(program):
        # Each sort and scatter over a row's six slots, however deep the program holds it.
        for equation in program.eqns:
            if equation.primitive.name in ("scatter", "sort") and equation.invars[0].aval.shape[-1:] == (6,):
                yield equation.primitive.name
            for inner in jaxprs_in_params(equation.params):
                yield from along_slots(inner)

    given = (segments > 0, exited, blocks)
    assert not list(along_slots(jax.make_jaxpr(planned)(*given).jaxpr))
    source, placed, used, numbered = planned(*given)
    np.testing.assert_array_equal(np.asarray(source)[0, :, 0], [1, 2, 0, 3])
    np.testing.assert_array_equal(np.asarray(placed)[0, :, 0], [-1, 0, 1, -1])
    assert int(used) == 2
    np.testing.assert_array_equal(np.asarray(numbered), np.asarray(blocks)[[1, 2]])


def test_a_decision_windows_padding_neither_stops_nor_keeps_a_pass_running():
    """A decision window's packed rows (`DecisionInputs.coordinates`: its padding its documents' 0, no tokens
    marked valid): the real tokens a stop pools and waits for (`loop_stopping.call_units`) are its documents'
    alone, the padding's run no document a pass keeps looping (`document_any`), its attention given no mask
    of them (row 17536's review: every padding run read as a live document, keeping a pass over every row)."""
    from dew.nn.backbones.loop_stopping import call_units, document_any
    from dew.nn.inputs import AttentionMetadata

    segments = jnp.asarray([[1, 1, 2, 2, 0, 0], [1, 1, 1, 0, 0, 0]])
    laid = coordinates(segments=segments, max_segments=3, right_padded=True)
    assert laid.valid is None
    real, heads, cap, trimmed = call_units({"attention_metadata": AttentionMetadata(coordinates=laid)})
    np.testing.assert_array_equal(np.asarray(real), np.asarray(segments) != 0)
    assert heads is not None and cap == 3 and trimmed is None
    np.testing.assert_array_equal(np.asarray(document_any(real, heads)), np.asarray(segments) != 0)


def test_a_call_given_its_attentions_visibility_keeps_each_row_one_unit():
    """A packed call whose attention is given its visibility (`AttentionMetadata.pairwise_mask`,
    `key_positions` or `key_runs`: each lets a token read any document's keys of its row) stops and
    compacts each row as one unit (`loop_stopping.call_units`), its documents read together as given; the
    same call without one, each document apart (row 17536's review: a document moved beside another's could
    read what it could not)."""
    from dew.nn.backbones.loop_stopping import call_units
    from dew.nn.inputs import AttentionMetadata

    packed = coordinates(segments=jnp.asarray([[1] * DOCUMENT + [2] * DOCUMENT] * ROWS), max_segments=2)
    alone = AttentionMetadata(coordinates=packed)
    assert call_units({"attention_metadata": alone})[1:3] != (None, 1)
    shape = (ROWS, 2 * DOCUMENT, 2 * DOCUMENT)
    given = dataclasses.replace(alone, pairwise_mask=jnp.ones(shape, bool))
    assert call_units({"attention_metadata": given})[1:3] == (None, 1)


PADDING = 8
"""The slots of padding past a right-padded call's documents."""

FUSED = {
    "sm90 flash, 32 rows of two documents": ("sm90", "flash", 32, 64, False),
    "sm90 flash, 32 rows of two documents right-padded": ("sm90", "flash", 32, 64, True),
    "sm90 flash, 2 rows of 32 documents right-padded": ("sm90", "flash", 2, 4, True),
    "sm103, 32 rows of two documents right-padded": ("sm103", None, 32, 64, True),
    "sm103, 2 rows of 32 documents": ("sm103", None, 2, 4, False),
}
"""Packed calls at sizes a run trains, each its GPU (compile-only), the attention named (FlashAttention) or
its route left to the selector (None), its rows, its documents' tokens (128 slots of documents a row) and
whether it pads its rows on the right."""


@pytest.mark.parametrize("case", list(FUSED))
def test_a_bf16_packed_stops_compacted_pass_attends_by_the_fused_route_its_whole_call_takes(case):
    """A bf16 packed call's stop on a GPU (compile-only, `FUSED`): every attention of the call running every
    pass over every row and of its compacted passes takes one fused route, none refused (`Route.refusal`)
    and none XLA's, and is launched in its program (an `ffi_call` of FlashAttention's, or the template's
    opaque kernel), FlashAttention where named: each compacted layout within the 64 its packed sequences
    hold (`Repack.capacities`), two rows' 32 documents of four tokens one compacted row's, where a compacted
    pass marked its right-padded call's valid tokens, which packed sequences cannot express, or bounded each
    compacted row by its group's every document, 129 (row 17536's review)."""
    from jax.sharding import Mesh

    from dew.nn import programs
    from dew.nn.kernels import generation

    target, named, rows, document, padded = FUSED[case]
    loop = Loop(3, layers=(1, 3), step_norm=False, exit_gate=True, exit_by="token", exit_threshold=0.5)
    length = 128 + (PADDING if padded else 0)
    looped = tiny(num_layers=4, dtype="bfloat16", loop=loop, max_seq_len=length)
    ids = jnp.zeros((rows, length), jnp.int32)
    slots = jnp.arange(length)
    segments = jnp.broadcast_to(jnp.minimum(slots, 127) // document + 1, ids.shape)
    padding = {"valid": jnp.broadcast_to(slots < 128, ids.shape), "right_padded": True} if padded else {}
    packed = coordinates(segments=segments, max_segments=128 // document, **padding)
    variables = jax.eval_shape(lambda: looped.init(jax.random.key(0), ids, coordinates=packed))
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), target)

    from jax._src.cudnn import fused_attention_stablehlo as cudnn_attention

    cudnn_fwd = (cudnn_attention._dot_product_attention_fwd_p,
                 cudnn_attention._dot_product_attention_fwd_p_wrapper)
    chosen = {} if named is None else {"attention": named}

    def attention_launch(found) -> str | None:
        if found.primitive.name == "ffi_call" and "flash" in str(found.params.get("target_name")):
            return "flash"
        if found.primitive in cudnn_fwd:
            return "cudnn"
        if programs.opaque(found):
            op_name = str(found.params.get("name") or found.params.get("name_and_src_info"))
            if op_name.startswith("attention_"):
                return "template"
        return None

    def attention_launches(jaxpr) -> list[str]:
        return [kind for found in programs.equations(jaxpr)
                if (kind := attention_launch(found)) is not None]

    def compacted_switches(jaxpr) -> list:
        def runs_layer(branch_jaxpr) -> bool:
            return any(eq.primitive.name == "dot_general" for eq in programs.equations(branch_jaxpr))

        switches = []
        for found in programs.equations(jaxpr):
            if (found.primitive.name != "cond" or found.params.get("branches_platforms") is not None
                    or len(found.params["branches"]) < 2):
                continue
            branches = found.params["branches"]
            if (all(runs_layer(branch.jaxpr) for branch in branches)
                    and not any(eq.primitive.name == "cond" and eq.params.get("branches_platforms") is None
                                and len(eq.params["branches"]) >= 2
                                and all(runs_layer(sub.jaxpr) for sub in eq.params["branches"])
                                for branch in branches for eq in programs.equations(branch.jaxpr))):
                switches.append(found)
        return switches

    def launched(opened):
        with (generation.assumed(target), generation.chosen(**chosen), generation.routes() as routes,
              jax.sharding.use_abstract_mesh(mesh)):
            traced = jax.make_jaxpr(lambda values: looped.apply(values, ids, coordinates=packed,
                                                                mutable=opened))(variables)
        attended = [(route.kernel, route.refusal) for route in routes if route.choice == "attention"]
        return attended, attention_launches(traced.jaxpr), compacted_switches(traced.jaxpr)

    whole_routes, whole_launches, whole_switches = launched([EXIT_PASSES, "intermediates"])
    compacted_routes, compacted_launches, switches = launched([EXIT_PASSES])
    assert set(whole_routes) == set(compacted_routes) and len(set(whole_routes)) == 1, (
        whole_routes, compacted_routes)
    ((kernel, refusal),) = set(whole_routes)
    assert refusal is None and kernel != "xla" and kernel == (named or kernel), (
        whole_routes, compacted_routes)
    expected = kernel if kernel in ("flash", "cudnn") else "template"
    assert not whole_switches, whole_switches
    assert switches, (case, compacted_routes)
    for switch in switches:
        for branch in switch.params["branches"]:
            branch_launches = attention_launches(branch.jaxpr)
            assert branch_launches and set(branch_launches) == {expected}, (
                case, expected, branch_launches)
    assert whole_launches and set(whole_launches) == {expected}, (expected, whole_launches)
    assert compacted_launches and set(compacted_launches) == {expected}, (expected, compacted_launches)
    assert len(compacted_launches) > len(whole_launches), (whole_launches, compacted_launches)
