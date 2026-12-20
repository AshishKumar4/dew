"""The recurrence template's issuers (`Tiles.issuers`, `Mosaic._issued`): each launch on the bundle its price
holds least, each product's at its own tiles, a forward alone's states ring (`Mosaic._ringed`), and the
walks' rings and roles derived on the issuer they run on (`Issuers.walks`, `Mosaic.derived`'s candidates)."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest
from test_recurrence_mosaic import _form, own_walks, resource_operands

from dew.nn.kernels import generation
from dew.nn.kernels.templates import bundles
from dew.nn.kernels.templates.recurrence import mainloop, template


@pytest.mark.parametrize("generation_name", ["sm90", "sm100"])
def test_a_forward_alone_runs_the_training_calls_block_at_its_own_states_ring(generation_name):
    """Nemotron-H 4B's SSD (96 heads 80 wide over 4,096 tokens), its walks on the device's own bundle
    (`own_walks`, as measured): its forward alone, its states launch past one wave at its own tiles and the
    training call's, runs the training call's block and chunk at the ring its own stage rule takes
    (`Mosaic._ringed`), in fewer waves than at the training call's: at the training call's four stages an
    H100 held three of its 960 programs a multiprocessor in three waves, 157 us, where two stages held four
    in two, 138 us (REC-states-ab3-h100-e81d55e9)."""
    q = k = jax.ShapeDtypeStruct((1, 4096, 8, 128), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 4096, 96, 80), jnp.bfloat16)
    g = beta = jax.ShapeDtypeStruct((1, 4096, 96), jnp.float32)
    bound = template.MOSAIC.bind(q, k, v, g, beta, delta=False, rounded=True)
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        tiles = own_walks(template.MOSAIC, bound, target)

        def waves(at: mainloop.Tiles) -> int:
            launches = template.MOSAIC._product_launches(bound, at, target, training=False)
            return template._waves(template._states_launch(launches), target)

        alone = tiles.product(training=False)
        assert (alone.block_v, alone.chunk) == (tiles.block_v, tiles.chunk)
        assert waves(alone) < waves(dataclasses.replace(tiles, forward=None))


def test_a_gated_delta_net_issues_each_launch_by_the_bundle_its_price_holds_least_on_an_h100():
    """Qwen3-Next's gated delta net (16 key and 32 value heads of 128 over 12,288 tokens) on an H100: its
    derived tiles issue some launch by mma.sync (`Tiles.issuers`, `Mosaic._issued`), each priced less
    there than on its own warpgroup MMA, and its training call's whole price below its price with every
    launch on its own: its query and key gradients ran 801 us on warpgroup MMA, 651 on mma.sync
    (REC-states-ab3-h100-e81d55e9)."""
    q = k = jax.ShapeDtypeStruct((1, 12288, 16, 128), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 12288, 32, 128), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, 12288, 32), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, 12288, 32), jnp.bfloat16)
    bound = template.MOSAIC.bind(q, k, v, g, beta, delta=True, rounded=True)
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        tiles = template.MOSAIC.derived(bound, target)
        own = dataclasses.replace(tiles, issuers=mainloop.Issuers())
        issued = template.MOSAIC.launch_prices(bound, tiles, target, training=True)
        priced = template.MOSAIC.launch_prices(bound, own, target, training=True)
    assert tiles.issuers.chosen and issued is not None and priced is not None
    assert all(issued[name] < priced[name] for name, _ in tiles.issuers.chosen if name in priced)
    assert sum(issued.values()) < sum(priced.values())


def test_a_write_gates_training_issuers_hold_its_fast_backward_on_an_h100():
    """An unrounded bf16 write gate (two heads of 64 over 256 tokens) on an H100: its query and key gradients
    on mma.sync hold more registers than a thread does at every value block, which no forward launch meets.
    Its derivation holds each training issuer it tries to its fast backward's resources (`Mosaic._issued`,
    `_backward_holds`): priced there, the gradient's trace refused its launch and the derivation raised."""
    bound = template.MOSAIC.bind(*resource_operands('a write gate', jnp.bfloat16, 1, 256), None,
                                 max_segments=None, bound=1.0, **_form('a write gate', jnp.bfloat16))
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        tiles = template.MOSAIC.derived(bound, target)
        assert tiles is not None
        trained = [name for name, _ in tiles.issuers.chosen if not mainloop.ran_alone(name)]
        assert not trained or template.MOSAIC._backward_holds(bound, tiles, target)


class _Halved(template.Mosaic):
    """The template pricing each launch its tiles try or take another issuer for at half its price."""

    def _quoted(self, ba, tiles, target, *, training):
        quote = super()._quoted(ba, tiles, target, training=training)
        if quote is None:
            return None
        product = tiles.product(training)
        per_kernel = tuple(
            (name, seconds / 2 if product.issuers.of(name) else seconds)
            for name, seconds in quote.per_kernel
        )
        return quote._replace(seconds=sum(seconds for _, seconds in per_kernel), per_kernel=per_kernel)


def test_a_forward_alones_issuers_are_held_to_its_own_tiles():
    """A gated delta net's forward alone on tiles of its own (`Tiles.forward`) whose ring overflows its
    block's shared memory, its training call's tiles holding: however its launches price on another issuer
    (each at half, `_Halved`), its derivation takes none for it (`Mosaic._issued`), its trial held to its
    own tiles, not the training call's."""
    q = k = jax.ShapeDtypeStruct((1, 1024, 16, 128), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 1024, 32, 128), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, 1024, 32), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, 1024, 32), jnp.bfloat16)
    bound = template.MOSAIC.bind(q, k, v, g, beta, delta=True, rounded=True)
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        tiles = template.MOSAIC.derived(bound, target)
        assert tiles is not None
        legal_alone = dataclasses.replace(tiles, forward=None, issuers=mainloop.Issuers())
        assert template.MOSAIC._product_holds(bound, legal_alone, target, training=False)
        issued_legal = _Halved()._issued(bound, dataclasses.replace(tiles, forward=legal_alone), target)
        alone = dataclasses.replace(tiles, stages=64, forward=None, issuers=mainloop.Issuers())
        assert not template.MOSAIC._product_holds(bound, alone, target, training=False)
        issued = _Halved()._issued(bound, dataclasses.replace(tiles, forward=alone), target)
    assert issued_legal.forward is not None and issued_legal.forward.issuers.chosen
    assert issued.forward == alone


def test_a_decayed_keys_launch_takes_the_issuer_chosen_for_its_own_kernel():
    """Kimi delta attention's training on an H100 erasing along reads of its own (`reads`): its forward
    forms its keys decayed to their chunks' ends by the weighted launch without the delta rule, a kernel of
    its own (`recurrence_decayed_keys`, `weighted_kernel`; erasing along its keys, it takes them from the
    delta rule's weighted launch, and its backward the ones its forward kept), which issues by the bundle its
    tiles chose for that kernel (`mainloop.issuing`'s `name`), not the delta rule's weighted launch's: by its
    function's name it read the other kernel's choice."""
    name, dtype = 'kimi-linear-kda', jnp.bfloat16
    operands = resource_operands(name, dtype, 1, 256)
    bound = template.MOSAIC.bind(*operands, None, max_segments=None, bound=1.0,
                                 reads=jax.ShapeDtypeStruct(operands[1].shape, dtype), **_form(name, dtype))
    synchronous = bundles.groups('sm90', dtype, scoped=True)[1][0].name
    with generation.assumed('sm90'):
        target = generation.gpu_target()
        tiles = template.MOSAIC.derived(bound, target)
        assert tiles is not None
        chosen = dataclasses.replace(tiles, forward=None, issuers=mainloop.Issuers(
            (('recurrence_decayed_keys', synchronous),)))
        launches = template.MOSAIC.launches(bound, chosen, target, backward=True)
    families = {launch.name: launch.family.name for launch in launches if launch.family is not None}
    assert families.get('recurrence_decayed_keys') == synchronous, families
    assert families.get('recurrence_weighted') != synchronous, families


@pytest.mark.parametrize('generation_name', ['sm90', 'sm100'])
def test_each_walk_takes_the_issuer_chosen_for_its_own_kernel(generation_name):
    """The 27B gated delta net's training on an H100 and a B200: its states and reverse walks, and its
    forward alone's states walk, each issue by the bundle its tiles chose for its kernel (`mainloop.issuing`),
    the other launches by their own: walking on the call's bundle whatever its tiles chose, a B200's reverse
    walk ran 751 us on tcgen05 where mma.sync's ran it in 469, its states walk 396 against 270
    (REC-states-ab3-b200-162e05ab)."""
    name, dtype = 'qwen3.5-27b-gdn', jnp.bfloat16
    bound = template.MOSAIC.bind(*resource_operands(name, dtype, 1, 256), None, max_segments=None, bound=1.0,
                                 **_form(name, dtype))
    synchronous = bundles.groups(generation_name, dtype, scoped=True)[1][0].name
    walks = ('recurrence_states', 'recurrence_reverse', 'recurrence_alone_states')
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        tiles = template.MOSAIC.derived(bound, target)
        assert tiles is not None
        chosen = dataclasses.replace(tiles, forward=None, issuers=mainloop.Issuers(
            tuple((walk, synchronous) for walk in walks)))
        launches = [*template.MOSAIC.launches(bound, chosen, target, backward=True),
                    *template.MOSAIC.launches(bound, chosen, target, backward=False)]
    families = {launch.name: launch.family.name for launch in launches if launch.family is not None}
    assert all(families.get(walk) == synchronous for walk in walks), families
    assert families.get('recurrence_output') != synchronous, families


def test_a_packed_walks_states_ring_is_staged_on_the_issuer_its_walk_runs_on():
    """Qwen3-Next's gated delta net trained over a packed 32k-token row (512 documents at most) on a B200, its
    walks on mma.sync (`Issuers.walks`, one of `Mosaic.derived`'s candidates, `_derived_on`): its ring derived
    on mma.sync's states launch: as many programs a multiprocessor as one stage's, in as few waves, with more
    of its loads in flight, where tcgen05's plan at that depth holds fewer. Staged on tcgen05's plan and run
    on mma.sync, it trained two roles three deep, 2.2-2.9% slower over 1, 8 and 64 documents than one role
    two deep (REC-walkers-ab2-b200). Which candidate trains the call is its launches' prices', not this."""
    q = k = jax.ShapeDtypeStruct((1, 32768, 16, 128), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 32768, 32, 128), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, 32768, 32), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, 32768, 32), jnp.bfloat16)
    starts = jax.ShapeDtypeStruct((1, 32768), jnp.bool_)
    bound = template.MOSAIC.bind(q, k, v, g, beta, None, starts, max_segments=512, bound=1.0,
                                 rounded=True)
    synchronous = bundles.groups('sm100', jnp.bfloat16, scoped=True)[1][0].name
    with generation.assumed('sm100'):
        target = generation.gpu_target()
        walked = template.MOSAIC._derived_on(bound, target, mainloop.Issuers(walks=synchronous), {})
        trained = walked.product(training=True)

        def states(at: mainloop.Tiles) -> mainloop.Launch:
            launches = template.MOSAIC._product_launches(bound, at, target, training=True)
            return template._states_launch(launches)

        issued, shallow = states(trained), states(dataclasses.replace(trained, stages=1))
        bundled = states(dataclasses.replace(trained, issuers=mainloop.Issuers()))
    assert issued.family is not None and issued.family.name == synchronous, issued.family
    assert trained.stages > 1 and issued.resident == shallow.resident > bundled.resident, (
        trained.stages, issued.resident, shallow.resident, bundled.resident)
    assert template._waves(issued, target) == template._waves(shallow, target)
