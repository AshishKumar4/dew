"""A looped decoder's stop over packed rows (`dew.nn.backbones.loop_stopping`): a row's exit gate pooling
each of its documents, and each later pass run over the documents still looping alone, each at its own slots,
repacked into the fewest rows of its device's (`compacted`)."""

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
from dew.nn.kernels import generation
from dew.nn.protocols import EXIT_PASSES, EXITS
from dew.registry import mixers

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
    drawn = jax.jit(lambda key: looped.init(key, ids, coordinates=packed))(jax.random.key(0))
    gate = np.random.default_rng(0x17537).normal(0, 2.0, (looped.emb_features + 1,))
    variables = {**drawn, "params": {**drawn["params"], "early_exit_gate": {
        "kernel": jnp.asarray(gate[:-1, None], jnp.float32), "bias": jnp.asarray(gate[-1:], jnp.float32)}}}
    # Each document's chance to exit at its first pass, its tokens' alike.
    sown = jax.jit(lambda values: looped.apply(values, ids, coordinates=packed,
                                               mutable=[EXITS])[1])(variables)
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
SELECTED = {"a selection of every key": 8, "a selection": 1, "a selection as a mask": 1}
"""The keys a QSA query keeps of those it sees, which the loop's passes share (`Loop.share_selection`)."""
PASSED = {"its first pass's keys": 3}
"""How far back a loop's later passes read their own keys beside their first pass's
(`Loop.pass_kv_window`)."""


@pytest.mark.parametrize("routed", [*ROUTED, *SELECTED, *PASSED])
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
    across its hole, numbered as two runs, chose its experts as two), as under a selection of keys the first
    pass left them, whose keys keep their slots (row 19653: every pass ran every row), and under the first
    pass's keys its later passes read, each gathered with its row, its documents the compacted row's (row
    20862's review: they kept every row while the pass ran two)."""
    from jax.extend.core import jaxprs_in_params

    mixture, width = ROUTED.get(routed, (None, 1))
    mixer = None if mixture is not None or routed in PASSED else mixers.build(
        "qsa_attention", indexer_n_heads=2, indexer_head_dim=8, indexer_budget=SELECTED[routed],
        indexer_compress_ratio=1)
    loop = Loop(3, layers=(1, 3), step_norm=False, exit_gate=True, exit_by="row", exit_threshold=0.5,
                share_selection=mixer is not None, pass_kv_window=PASSED.get(routed))
    looped = tiny(num_layers=4, dtype="float32", loop=loop, mixture=mixture, mixer=mixer)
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
        with generation.chosen(**({"attention": "reference"} if "mask" in routed else {})):
            return jax.jit(lambda values: looped.apply(
                values, ids, coordinates=packed, mutable=opened)).trace(variables)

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
    assert mixer is not None or not list(unswitched(traced.jaxpr.jaxpr))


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


LAUNCHES = frozenset({"__rime$kernel", "mosaic_gpu_v2"})
"""The custom calls a fused kernel's launch lowers to: Rime's (`librime_xla`'s, a `rime.*` composite's) and a
Mosaic GPU kernel's."""


def _compaction_branch_ops(exe) -> list[tuple[int, set[str]]]:
    """Return `(all_gathers, launching)` for each branch of the inner compaction `conditional`: the modules
    that launch a fused kernel in it (`LAUNCHES`), by name. A module's launches may number otherwise at each
    branch's rows, each priced at its own (attention takes a row's queries whole in one launch, or split in
    two)."""
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import hlo_module

    mod = hlo_module(exe)
    assert mod is not None
    by_comp: dict[str, list[hlo.Instruction]] = {}
    for inst in hlo.instructions(mod):
        by_comp.setdefault(inst.computation, []).append(inst)

    def subtree_ops(comp_name: str) -> tuple[int, set[str]]:
        ag, launching = 0, set()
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
                elif inst.opcode == "custom-call" and inst.custom_call_target in LAUNCHES:
                    launching.add(inst.proto.metadata.op_name.partition("/shard_map/")[0].rpartition("/")[2])
                stack.extend(inst.called)
        return ag, launching

    for insts in by_comp.values():
        for inst in insts:
            if inst.opcode == "conditional" and len(inst.called) == 2:
                counts = [subtree_ops(branch) for branch in inst.called]
                if all(launching for _, launching in counts):
                    return counts
    raise AssertionError("no compacted two-branch conditional executing fused kernels found in HLO")


def _check_whole_row_compaction_sm103_hlo() -> None:
    """Compile whole-row compaction over Explicit `('data', 'sequence')` on `sm103` and verify zero
    all-gathers from whole-row gather/scatter plus branch-matched communication and spill-free launches on
    the full block-routed right-padded model."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.distributed.placement import unboxed
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import assembled, refusals
    from dew.nn.kernels.generation import compile_only_gpus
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

    # Rime's attention named, whose launches this witness holds spill-free (a B300's default is cuDNN's).
    with (compiling_for("sm103", b300_mesh), jax.set_mesh(b300_mesh), nn.logical_axis_rules(DEFAULT_RULES),
          generation.chosen(attention="rime")):
        raw_specs = unboxed(jax.eval_shape(init_call, jax.eval_shape(jax.random.key, 0), ids_spec, val_spec))
        var_specs = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=replicated),
                                 raw_specs)
        with refusals.scope():
            compacted_exe = jax.jit(apply_call).lower(var_specs, ids_spec, val_spec).compile()
            assert not refusals.misses()
    (full_ag, full_launching), (narrow_ag, narrow_launching) = _compaction_branch_ops(compacted_exe)
    assert narrow_ag <= full_ag, (full_ag, narrow_ag)
    assert narrow_launching == full_launching, (full_launching, narrow_launching)
    binaries = assembled.binaries(compacted_exe)
    assert binaries and not any(b.frame for b in binaries), binaries
