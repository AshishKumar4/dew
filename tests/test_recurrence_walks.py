"""The recurrence template's states and reverse walks as they schedule their programs: a wave of programs
taking their turns of a row's live (sequence, tile) pairs, or a program a pair (`mainloop.walk_lanes`,
`mainloop.lane_walks`), as traced for a GPU and as each ring depth's plan records them."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from dew.nn import programs
from dew.nn.kernels import generation, recurrence_chunk
from dew.nn.kernels.templates import emission, refusals
from dew.nn.kernels.templates.recurrence import mainloop, template

pytestmark = pytest.mark.kernel


@pytest.mark.parametrize('packed', [True, False], ids=['packed', 'one row'])
@pytest.mark.parametrize('target', ['sm103', 'sm90'])
def test_a_rows_walks_fill_the_device_or_take_a_program_a_pair(target, packed):
    """A gated delta net's training step over a 32,768-token row (16 key and 32 value heads of 128), traced
    as its GPU runs it: each states and reverse walk's launched grid (`mainloop.walk_lanes`). Packed, its
    documents unbounded (`max_segments` None: a sequence a chunk laid, 512), one wave of programs on one axis,
    each taking its turns of the pairs of a live sequence and a head's value block (`mainloop.lane_walks`):
    not a program a laid sequence, head and value block, which launched 65,536 programs to walk a few dozen
    documents' few thousand tiles, nor a lane of a tile's sequences, whose whole tiles left the rest of a
    wave idle. Unpacked, its one sequence's pairs fewer than a wave, a program a pair on the sequences' and
    tiles' own axes, which takes no turns."""
    from kernel_compile import lowered_for

    shape = jax.ShapeDtypeStruct
    length = 32768
    keyed = shape((1, length, 16, 128), jnp.bfloat16)
    operands = (keyed, keyed, shape((1, length, 32, 128), jnp.bfloat16), shape((1, length, 32), jnp.float32),
                shape((1, length, 32), jnp.bfloat16), shape((1, length), jnp.bool_))

    def step(q, k, v, g, beta, starts):
        out, final = recurrence_chunk.chunk_gated_delta_rule(
            q, k, v, g, beta, starts=starts if packed else None, max_segments=None)
        return out.astype(jnp.float32).sum() + final.sum()

    traced: list = []
    with refusals.scope():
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



@pytest.mark.parametrize('target', ['sm103', 'sm100'])
def test_a_walks_record_at_each_ring_depth_is_its_trace_there(target):
    """A gated delta net's training call over a packed 32,768-token row (16 key and 32 value heads of 128,
    its documents unbounded): its walks as the plan records them at each depth of its states ring, replayed
    from a trace at one stage (`template.planned`, `Launch.deepened`), are as a trace at that depth records
    them: each walk's programs, the pairs its plan counts and its residency, which the depth moves
    (`mainloop.WalkGrid`). Replayed at the shallow trace's grid and pairs, a deeper ring holding a program
    fewer a multiprocessor counted a wave more than it runs (`template._waves`)."""
    shape = jax.ShapeDtypeStruct
    length = 32768
    keyed = shape((1, length, 16, 128), jnp.bfloat16)
    gates = shape((1, length, 32), jnp.float32), shape((1, length, 32), jnp.bfloat16)
    with refusals.scope(), generation.assumed(target):
        facts = template.Mosaic.launched()
        bound = template.MOSAIC.bind(keyed, keyed, shape((1, length, 32, 128), jnp.bfloat16), *gates, None,
                                     shape((1, length), jnp.bool_), max_segments=None, bound=1.0,
                                     rounded=True)
        tiles = template.MOSAIC.derived(bound, facts)

        def walks(stages: int, target) -> dict:
            at = dataclasses.replace(tiles, stages=stages)
            return {launch.name: (launch.programs, launch.walked(facts.multiprocessors), launch.resident)
                    for launch in template.MOSAIC.launches(bound, at, target, backward=True)
                    if launch.name.split("__")[0] in mainloop.WALKS}

        depths = range(1, template._states_ring_limit(bound, tiles.chunk) + 1)
        replayed = {stages: walks(stages, facts) for stages in depths}
        # Each depth traced there, as a launch at it runs (`Mosaic.launches` of no target).
        traced = {stages: walks(stages, None) for stages in depths}
    assert replayed == traced, (replayed, traced)
    # Some depth moves the states walk's residency, and with it its grid.
    assert len({at["recurrence_states"][2] for at in traced.values()}) > 1, traced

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
