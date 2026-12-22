"""The recurrence template's forked calls on the compile gate (`kernel_compile`): a call over a forked
call's documents, entering a table of a given memory and keeping its stored finals (`chunked_launch.Forked`),
compiled by Mosaic on this CPU for each family's bundle, each build's launches stepped down by its own spills
(`kernel_compile.each_build`); the forked walk's own numerics are `test_recurrence_forked`'s."""

import functools

import jax
import jax.numpy as jnp
import pytest
from generation_support import COMPILES_ON_CPU
from kernel_compile import each_build, mosaic_failures, spill_roles, spills
from recurrence_gate_support import compiled_rung
from test_recurrence_mosaic import RATED, RESOURCE_SHAPES, _form, _ran, _skipped, resource_operands

from dew.nn.kernels import chunked_launch, generation
from dew.nn.kernels.templates import refusals
from dew.nn.kernels.templates.recurrence import chunk_forward, mainloop_backward, template

pytestmark = pytest.mark.kernel


FORKED_GATE = [*(('sm90', name, True) for name in RESOURCE_SHAPES if name != 'a 192-wide value head'),
               ('sm90', 'qwen3.5-27b-gdn', False), ('sm90', 'nemotron-h-4b-ssd', False),
               *((target, name, True) for target in ('sm80', 'sm100')
                 for name in ('qwen3.5-27b-gdn', 'kimi-linear-kda'))]
"""The forked gate's cases (`forked_case`), `(target, geometry, training)`: each scoreboard geometry's 16-bit
training pass over a forked call on an H100, and the forward of each kind of write, the delta rule's with its
entry writes and the rated scan's gated keys; on each other family the gated delta net's training pass and
Kimi delta attention's, its reverse launch taking the state memory and the table."""


def forked_case(target: str, name: str, training: bool) -> tuple:
    """`name`'s 16-bit call over a forked call's three documents a row, entering a table of a given memory
    and two stored slots (`chunked_launch.Forked`), the gated delta net's with an entry write, at the
    template's derived tiles on `target` (a forward alone at its own, `_ran`), its forward or training pass
    as a gate case (`KernelCase`): its documents laid as a packed call's and its table as the walks take
    it (`template.forked_table`). Returns the case (None where the template derives no tiles), the bound
    call, its derived tiles and the same call unforked, bound."""
    from fla_gdn_support import KernelCase

    facts = generation.gpu_target(target)
    family = template.bundle(facts)
    q, k, v, g, beta, h0 = resource_operands(name, jnp.bfloat16, 1, 256)
    given = jax.ShapeDtypeStruct((1, 1, *h0.shape[1:]), jnp.float32)
    slots = jax.ShapeDtypeStruct((1, 3), jnp.int32)
    entry = None if name != 'qwen3.5-27b-gdn' else (
        jax.ShapeDtypeStruct((1, 3, 1, *k.shape[2:]), jnp.float32),
        jax.ShapeDtypeStruct((1, 3, 1, *v.shape[2:]), jnp.float32),
        jax.ShapeDtypeStruct((1, 3, v.shape[2]), jnp.float32))
    forked = chunked_launch.Forked(slots, slots, slots, entry, 2)
    skip = list(_skipped(name).values())
    bind = functools.partial(template.MOSAIC.bind, bound=None if name in RATED else 1.0,
                             **_form(name, jnp.bfloat16), **_skipped(name))
    bound, unforked = bind(q, k, v, g, beta, given, None, forked=forked), bind(q, k, v, g, beta, h0, None)
    with generation.assumed(facts):
        tiles = template.MOSAIC.derived(bound, facts)
    if tiles is None:
        return None, bound, tiles, unforked
    table, starts, firsts, _ = template.table_shapes(given, forked, q.shape[1], tiles.chunk)
    segments = forked.loads.shape[1]
    formed = {key: value for key, value in _form(name, jnp.bfloat16).items() if key != 'wide' or not training}
    cotangents = [jax.ShapeDtypeStruct(v.shape, jnp.bfloat16), h0] if training else []
    tabled, laid_table = jax.tree.flatten(table)

    def call():
        def fn(*operands):
            (q, k, v, g, beta, starts, firsts), leaves, rest = (operands[:7], operands[7:7 + len(tabled)],
                                                                operands[7 + len(tabled):])
            *rest, fused = rest if skip else (*rest, None)
            forked = jax.tree.unflatten(laid_table, leaves)
            documents = {'starts': starts, 'firsts': firsts, 'max_segments': segments}
            if training:
                return mainloop_backward.gradients(q, k, v, g, beta, None, *rest, tiles=tiles, family=family,
                                                   forked=forked, skip=fused, **documents, **formed)
            return chunk_forward.forward(q, k, v, g, beta, None, tiles=_ran(tiles, training=False),
                                         family=family, forked=forked, skip=fused, **documents, **formed)

        return fn, (q, k, v, g, beta, starts, firsts, *tabled, *cotangents, *skip)

    label = f"{name} bfloat16 {'training' if training else 'forward'} forked {_ran(tiles, training=training)}"
    return KernelCase(label, call), bound, tiles, unforked


@COMPILES_ON_CPU
@pytest.mark.parametrize(('target', 'name', 'training'), FORKED_GATE)
def test_a_forked_calls_walks_keep_its_table_spilling_none(target, name, training):
    """A forked call's launches (`forked_case`) compiled by Mosaic on this CPU for `target`: its walks taking
    each document's memory up from the call's table and keeping its stored finals (`table.Taking`,
    `table.Returning`; ledger 5376) lower, every kernel spilling none and every report read
    (`kernel_compile.mosaic_failures`), at the tiles a run settles on: a launch spilling at its derived tiles
    refused and the call derived again, as a run's compile steps it down (`refusals.refuse_launch`,
    `stepped_down`; such a spill the register model's miss, row 5357). A call whose table walk the template
    derives no tiles for is one it derives none for unforked, the template ineligible for it alike: the
    table's slice a step holds no call out the walk takes otherwise; and a training pass whose gradient the
    fast backward takes for neither (`Mosaic.trains`: a write gate without the delta rule, unrounded) is
    one it trains for neither."""
    # Each build's ladder its own (`each_build`): a build that holds keeps its derived tiles, one that
    # declines leaves the next build's ladder to run.
    for build in each_build(target):
        _forked_ladder(target, name, training, build)


def _forked_ladder(target: str, name: str, training: bool, build: str) -> None:
    """`test_a_forked_calls_walks_keep_its_table_spilling_none`'s ladder under the CUDA `build` alone: its
    launches stepped down by that build's spills and their roles (`spills`, `spill_roles`) until none spills,
    or a rung derives none, where the call unforked derives none either. Intermediate rungs that only adjust
    spilling launches' caps probe only those launches (`probed_case`); the settled configuration always
    compiles the full program."""
    facts, stepped = generation.gpu_target(target), set()
    prev_base, prev_owners = None, None
    while True:
        case, bound, tiles, unforked = forked_case(target, name, training)
        if case is not None and training:
            with generation.assumed(facts):
                if not template.MOSAIC.trains(bound, facts):
                    assert not template.MOSAIC.trains(unforked, facts), name
                    return
        if case is None:
            with generation.assumed(facts):
                assert template.MOSAIC.derived(unforked, facts) is None, f"{name}: forked alone derives none"
                assert not template.MOSAIC.eligible(bound, facts)
            return
        owners = prev_owners if prev_owners and template._base(tiles) == prev_base else None
        for found in compiled_rung([case], target, build, owners):
            spilling = set().union(*spills(found).values())
            if spilling and tiles not in stepped:
                break
        else:
            assert mosaic_failures(found) == [], build
            return
        stepped.add(tiles)
        prev_base = template._base(tiles)
        prev_owners = template._owners(spilling, template.MOSAIC.launches(bound, tiles, facts,
                                                                          backward=training))
        # The roles each spill stood in, as the build's certification states them, its ladder's steps.
        with generation.assumed(facts):
            roles = spill_roles(found)
            refusals.refuse_launch(template.MOSAIC, bound, tiles,
                                 {kernel: roles.get(kernel) for kernel in spilling})
