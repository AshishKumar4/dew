"""The recurrence template's states and reverse walks as they schedule their programs: a wave of programs
taking their turns of a row's live (sequence, tile) pairs, or a program a pair (`mainloop.walk_lanes`,
`mainloop.lane_walks`), as traced for a GPU and as each ring depth's plan records them."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest
from test_recurrence_mosaic import _form, resource_operands

from dew.nn import programs
from dew.nn.kernels import generation, recurrence_chunk
from dew.nn.kernels.templates import bundles, emission, refusals
from dew.nn.kernels.templates.recurrence import mainloop, template

pytestmark = pytest.mark.kernel


@pytest.mark.parametrize('packed', [True, False], ids=['packed', 'one row'])
def test_a_rows_walks_fill_the_device_or_take_a_program_a_pair(packed):
    """A gated delta net's training step over a 32,768-token row (16 key and 32 value heads of 128), traced
    as a B300 runs it: each states and reverse walk's launched grid (`mainloop.walk_lanes`). Packed, its
    documents unbounded (`max_segments` None: a sequence a chunk laid, 512), one wave of programs on one axis,
    each taking its turns of the pairs of a live sequence and a head's value block (`mainloop.lane_walks`):
    not a program a laid sequence, head and value block, which launched 65,536 programs to walk a few dozen
    documents' few thousand tiles, nor a lane of a tile's sequences, whose whole tiles left the rest of a
    wave idle. Unpacked, its one sequence's pairs fewer than a wave, a program a pair on the sequences' and
    tiles' own axes, which takes no turns."""
    from kernel_compile import lowered_for

    shape, target, length = jax.ShapeDtypeStruct, 'sm103', 32768
    keyed = shape((1, length, 16, 128), jnp.bfloat16)
    operands = (keyed, keyed, shape((1, length, 32, 128), jnp.bfloat16), shape((1, length, 32), jnp.float32),
                shape((1, length, 32), jnp.bfloat16), shape((1, length), jnp.bool_))

    def step(q, k, v, g, beta, starts):
        out, final = recurrence_chunk.chunk_gated_delta_rule(
            q, k, v, g, beta, starts=starts if packed else None, max_segments=None)
        return out.astype(jnp.float32).sum() + final.sum()

    traced: list = []
    # The recurrence template's walks, named: the delta rule's default route takes Rime's launches first.
    with refusals.scope(), generation.chosen(gated_delta_rule="mosaic_gpu"):
        lowered_for(jax.grad(step, argnums=(0, 1, 2, 3, 4)), operands, target, kept=traced)
    with generation.assumed(target):
        multiprocessors = generation.gpu_target().multiprocessors
    # Each walk's grid, and the programs a wave of it holds: every multiprocessor at the residency its plan
    # compiled it at (`emission.resident_of`).
    grids = [(tuple(mesh.grid), tuple(mesh.grid_names), multiprocessors * emission.resident_of(eqn))
             for eqn in programs.equations(traced[0].jaxpr) if eqn.primitive.name == "mpmd_map"
             for mesh in eqn.params["meshes"] if "sequences" in (getattr(mesh, "grid_names", None) or ())]
    assert len(grids) == 2, grids
    if packed:
        assert all(grid == (wave,) and names == ("sequences",) for grid, names, wave in grids), grids
    else:
        assert all(names[:3] == ("sequences", "heads", "blocks") and grid[0] == 1
                   for grid, names, _ in grids), grids



def test_a_waves_walks_take_each_live_pair_once_and_as_many_chunks_as_each_other():
    """A wave's walk programs (`mainloop.lane_walks`) over a table of five live sequences of 9, 7, 4, 2 and 1
    chunks among empty ones, at three heads of two value blocks, seven programs: each pair of a live sequence
    and a tile walked once over them all, and every program's chunks within the longest sequence's of every
    other's (each turn of pairs a program's own place, from its far end every other turn). A lane of a
    tile's sequences each left a wave's every program past its whole tiles none."""
    chunks = jnp.asarray([4, 0, 9, 2, 0, 7, 1, 0], jnp.int32)
    zeros = jnp.zeros_like(chunks)
    table = mainloop.walks_table(zeros, chunks, jnp.arange(8, dtype=jnp.int32), zeros, zeros, zeros, zeros)
    tiles, programs = {"heads": 3, "blocks": 2}, 7

    def walked(sequence, tile):
        return int(sequence.row), int(sequence.chunks), (int(tile["heads"]), int(tile["blocks"]))

    def entry(at, column):
        return at.get()[column]

    taken, loads = [], []
    for lane in range(programs):
        walks = mainloop.lane_walks(table, jnp.int32(lane), programs, tiles, entry, walked)
        mine = [walks.at(k) for k in range(int(walks.total))]
        taken += [(row, tile) for row, _, tile in mine]
        loads.append(sum(count for _, count, _ in mine))
    assert sorted(taken) == sorted((row, (head, block)) for row in (0, 2, 3, 5, 6) for head in range(3)
                                   for block in range(2)), taken
    assert max(loads) - min(loads) <= 9, loads


@pytest.mark.parametrize(('generation_name', 'form', 'pinned', 'other'), [
    ('sm90', 'qwen3.5-27b-gdn', (*mainloop.WALKS, 'recurrence_alone_states'), 'recurrence_output'),
    ('sm100', 'qwen3.5-27b-gdn', (*mainloop.WALKS, 'recurrence_alone_states'), 'recurrence_output'),
    ('sm90', 'kimi-linear-kda', ('recurrence_decayed_keys',), 'recurrence_weighted')])
def test_a_launch_runs_on_the_issuer_its_tiles_name_for_its_kernel(generation_name, form, pinned, other):
    """A training call whose tiles name an issuer for some of its kernels (`Tiles.issuers`), its walks or, the
    call erasing along reads of its own, its decayed keys': each of those launches is planned on that issuer
    and the others on their own. Walking on the call's bundle whatever its tiles chose, a B200's reverse walk
    ran 751 us where mma.sync's ran it in 469."""
    operands = resource_operands(form, jnp.bfloat16, 1, 256)
    reads = {'reads': operands[1]} if form == 'kimi-linear-kda' else {}
    bound = template.MOSAIC.bind(*operands, None, max_segments=None, bound=1.0, **reads,
                                 **_form(form, jnp.bfloat16))
    synchronous = bundles.groups(generation_name, jnp.bfloat16, scoped=True)[1][0].name
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        tiles = dataclasses.replace(template.MOSAIC.derived(bound, target), forward=None,
                                    issuers=mainloop.Issuers(tuple((name, synchronous) for name in pinned)))
        launches = [launch for backward in (True, False)
                    for launch in template.MOSAIC.launches(bound, tiles, target, backward=backward)]
    families = {launch.name: launch.family.name for launch in launches if launch.family is not None}
    assert all(families.get(name) == synchronous for name in pinned), families
    assert families.get(other) != synchronous, families
