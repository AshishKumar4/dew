"""Prefix runs: a run trains and serves one mask.

The data stage `Blocks` makes a packed row's blocks, each document's
first tokens, its prompt, or a user's runs. The objective trains on
them, scoring no target in its source's block, and a served prompt
takes the same blocks (`prompt_blocks`). The trained loss agrees with
float64 under the mask `block_causal` writes apart from Dew (check 1); a
served rollout is bitwise the one a request carrying the trained blocks
gets; the counted targets are exact; with no prefix the loss is the
causal one, bitwise.
"""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from block_support import VOCAB, block_causal, model, wrapped
from model_support import TINY_DECODER, attending, model_draw
from reference_error import as_given, assert_as_exact
from serving_support import Served, admission_bytes, assert_same_draws, assert_served_as_exact

from dew.batch import BLOCKS_FIELD, TEXT_KEY
from dew.inference.serving import Server
from dew.inference.serving_caches import PagedKV
from dew.inference.serving_rows import PagedRows
from dew.inference.tasks import TextGeneration
from dew.layout import coordinates, prefix_blocks
from dew.nn.inputs import ModelInputs
from dew.nn.mixers import AttentionMixer
from dew.nn.visibility import served_blocks
from dew.objectives.lm import LMObjective
from dew.objectives.lm.objective import batch_text
from dew.sampling import Sampling

SEQ = 8
ROW = SEQ + 1
PREFIX = 3
BATCH = 2
PROMPT = 5
NEW = 3
SEEDS = {
    "prefix run loss": 32, "wrapped prefix run loss": 32,
    "served prefix 3 run": 256, "served prefix prompt run": 256,
    "served blocks": 256, "served blocks-in-pieces": 256, "served blocks-over-a-prefix-run": 256,
    "served scattered-in-pieces": 128, "served images-and-blocks": 128,
    "shared pages (0, 0, 4)": 128, "shared pages (0, 0, 8)": 256, "shared pages (0, 8)": 256,
    "prefix 3 harness likelihood": 256, "prefix prompt harness likelihood": 128}
"""Each site's declared seeds by its label, the served sites' paired with the full forward
(`assert_served_as_exact`) and the others' the reference compared with itself: sized by `seeds_for` on
armada's CPUs (2026-11-12, eg-sized2 at 0aed05577f7), where each run sized it again (5 to 44 s a site)."""

SEGMENTS = np.asarray([[1, 1, 1, 1, 1, 2, 2, 2, 0], [1, 1, 1, 1, 1, 1, 2, 2, 2]], np.int32)
POSITIONS = np.asarray([[0, 1, 2, 3, 4, 0, 1, 2, 0], [0, 1, 2, 3, 4, 5, 0, 1, 2]], np.int32)
BLOCKS = np.asarray([[1, 1, 1, -1, -1, 2, 2, 2, -1], [1, 1, 1, -1, -1, -1, 2, 2, 2]], np.int32)
"""Each packed row's blocks under `PREFIX`: each document's first tokens, numbered by the document."""


def blocky(images: bool = False):
    """A decoder whose one kind reads its blocks whole, so a prefix run trains and serves on it, and with
    `images` its images too."""
    return model(full_attention={"mixer": AttentionMixer(bidirectional_blocks=True,
                                                         bidirectional_images=images)})


def packed_batch(tokens):
    """The packed rows `tokens` as the data pipeline lays them out: their coordinates, and their blocks."""
    laid = coordinates(segments=SEGMENTS, positions=POSITIONS, max_segments=ROW, right_padded=True, xp=np)
    return {TEXT_KEY: tokens, "text_coordinates": laid, "text_block_groups": BLOCKS}


def counted_targets() -> np.ndarray:
    """Which targets count, written apart from Dew: a target of its source's document, unless both
    lie in one block, which the source reads whole."""
    same_document = (SEGMENTS[:, :-1] == SEGMENTS[:, 1:]) & (SEGMENTS[:, 1:] != 0)
    same_block = (BLOCKS[:, :-1] == BLOCKS[:, 1:]) & (BLOCKS[:, :-1] >= 0)
    return same_document & ~same_block


def trained(objective, params, tokens):
    """The objective's per-token losses and the targets it scores, over the packed rows."""
    scores = objective.token_scores(params, batch_text(packed_batch(tokens)))
    return scores.losses, scores.weights


def masked(decoder, params, tokens):
    """The shifted losses under `block_causal`'s mask over the packed rows, and the targets that count."""
    keep = block_causal(BLOCKS, segments=SEGMENTS)[:, :-1, :-1]
    logits = decoder.apply(params, tokens[:, :-1], segment_ids=SEGMENTS[:, :-1], positions=POSITIONS[:, :-1],
                           attention_pairwise_mask=jnp.asarray(keep))
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, tokens[:, 1:])
    return losses, jnp.asarray(counted_targets(), losses.dtype)


def test_a_prefix_runs_task_serves_the_blocks_the_run_trained_on():
    """A prefix run's task serves the trained mask: its greedy cached rollout is bit for bit the rollout
    the same model's causal task gives a request that carries the run's blocks itself, each prompt's
    first `PREFIX` real tokens one block (`prefix_blocks`, the rule the run's data stage writes): the same
    program on the same mask. That a cached rollout reads its blocks as a full pass does is
    tests/test_block_visibility.py's check 1."""
    decoder = blocky()
    params = jax.jit(decoder.init)(jax.random.key(0), jnp.zeros((1, PROMPT), jnp.int32))
    prompt = jax.random.randint(jax.random.key(1), (BATCH, PROMPT), 0, VOCAB)
    served = LMObjective(decoder, SEQ, prefix=PREFIX).build_task(params, processor=None)(prompt, NEW, key=0)
    places = jnp.broadcast_to(jnp.arange(PROMPT), prompt.shape)
    blocks = prefix_blocks(jnp.ones(prompt.shape, jnp.int32), places, PREFIX)
    causal = LMObjective(decoder, SEQ).build_task(params, processor=None)
    given = causal(ModelInputs(prompt, {BLOCKS_FIELD: blocks}), NEW, key=0)
    np.testing.assert_array_equal(served.tokens, given.tokens)
    np.testing.assert_array_equal(served.raw_log_probs, given.raw_log_probs)


def test_a_saved_prefix_runs_bundle_serves_as_the_runs_own_task(tmp_path):
    """A prefix run's checkpoint read as a bundle (`Pretrained.from_run`) builds its task from the run's own
    declaration (ledger 3007), as the run's own loader does (`TextGeneration.from_run`): its prefix and the
    numerics its step trained in, where the bundle had built a task from the generation config its
    export writes, which states neither. Their greedy rollouts agree bit for bit, and a bundle loaded from
    the export, which writes the run's declaration beside its config, builds the run's own task again
    in the run's own dtypes where the load states none, from the folder a load selects (row 4314), where
    it had built a causal one in bfloat16 from the generation config alone."""
    import json

    from affine_run import Replaying

    from dew.checkpoints import Checkpoints
    from dew.data.dataset import Loader
    from dew.interop.pretrained import Pretrained
    from dew.nn.kernels import generation
    from dew.nn.numerics import Numerics
    from dew.objectives.lm import Samples
    from dew.registry import ModelConfig, to_record
    from dew.training import Trainer

    decoder = blocky()
    greedy = Sampling(temperature=0, eos_token_ids=(VOCAB - 1,), pad_token_id=VOCAB - 2)
    trained_in = Numerics(forms="accurate")
    objective = LMObjective(decoder, SEQ, prefix=PREFIX, samples=Samples([1, 2, 3], NEW, sampling=greedy))
    checkpoints = Checkpoints(str(tmp_path), keep=1)
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), checkpoints=checkpoints)
    tokens = np.asarray(jax.random.randint(jax.random.key(2), (jax.device_count(), SEQ + 1), 1, VOCAB))
    stream = Loader(train=lambda partition: Replaying(lambda position: {TEXT_KEY: tokens}), val=None,
                    records=None, batch=jax.device_count())
    # The run's numerics, as a run sets them about its fit (`RunConfig.train`).
    with generation.run_precision(trained_in):
        trainer.fit(stream, steps=1, log_every=100, checkpoint_every=1)
    checkpoints.wait()
    model = to_record(ModelConfig.from_model(decoder), ModelConfig)
    record = {"objective": "lm", "data": {"seq_len": SEQ}, "model": model}
    (tmp_path / "run.json").write_text(json.dumps(record))
    native = TextGeneration.from_run(str(tmp_path))
    bundle = Pretrained.from_run(str(tmp_path))
    task = bundle.pipeline()
    assert (task.prefix, task.precision) == (native.prefix, native.precision) == (PREFIX, trained_in)
    prompt = jax.random.randint(jax.random.key(1), (BATCH, PROMPT), 0, VOCAB)
    ours, theirs = task(prompt, NEW, key=0), native(prompt, NEW, key=0)
    np.testing.assert_array_equal(ours.tokens, theirs.tokens)
    np.testing.assert_array_equal(ours.raw_log_probs, theirs.raw_log_probs)
    # A policy given in the run's place stops and pads where the run's does.
    given = bundle.text_generation(sampling=Sampling(temperature=0.5)).sampling
    assert given.temperature == 0.5
    assert (given.eos_token_ids, given.pad_token_id) == ((VOCAB - 1,), VOCAB - 2)
    bundle.save(tmp_path / "export")
    # Loaded stating no dtypes: the run's own, which the export carries beside its declaration, where a
    # load of a source with none computes in bfloat16; and from a folder of a release, its own.
    (tmp_path / "release").mkdir()
    bundle.save(tmp_path / "release" / "model")
    selected = Pretrained.load(tmp_path / "release", subfolder="model")
    loaded = Pretrained.load(tmp_path / "export")
    assert jnp.dtype(loaded.model.dtype) == jnp.dtype(selected.model.dtype) == jnp.float32
    assert jax.tree.map(lambda leaf: leaf.dtype, loaded.variables) == jax.tree.map(
        lambda leaf: leaf.dtype, jax.device_get(bundle.variables))
    # Dtypes a load states take the run's place, each on its own.
    stated = Pretrained.load(tmp_path / "export", dtype=jnp.bfloat16)
    narrow = Pretrained.load(tmp_path / "export", param_dtype=jnp.bfloat16)
    assert (jnp.dtype(stated.model.dtype), jnp.dtype(narrow.model.dtype)) == (jnp.bfloat16, jnp.float32)
    assert {leaf.dtype for leaf in jax.tree.leaves(narrow.variables["params"])} == {jnp.dtype(jnp.bfloat16)}
    exported = loaded.pipeline()
    assert (exported.prefix, exported.precision) == (PREFIX, trained_in)
    assert (selected.settings, selected.numerics) == (loaded.settings, loaded.numerics)
    # The run's own task over the same weights on the host, where the export's loads them: one program.
    home = dataclasses.replace(bundle, variables=jax.device_get(bundle.variables)).pipeline()
    again, run = exported(prompt, NEW, key=0), home(prompt, NEW, key=0)
    np.testing.assert_array_equal(again.tokens, run.tokens)
    np.testing.assert_array_equal(again.raw_log_probs, run.raw_log_probs)


WHOLE = {"slots": 2, "capacity": 64, "admission": 2}
"""A dense server prefilling each prompt whole, its three requests queued past its two slots."""
PIECES = {"slots": 2, "capacity": 64, "cache": PagedKV(page_size=16, pages=8), "chunk": 2}
"""A paged server prefilling in pieces of 2 tokens, shorter than the prompts' blocks."""
SHARED = {"slots": 2, "capacity": 64, "cache": PagedKV(page_size=4, pages=40, prefix_cache=True)}
"""A paged server sharing its full pages of 4 prompt tokens with a later prompt that agrees with them."""


THREE = (Served(5), Served(6), Served(7))
"""Three prompts of several lengths carrying no groups: a prefix run's server makes their blocks."""
CARRIED = tuple(Served(len(blocks), {BLOCKS_FIELD: blocks})
                for blocks in [(-1, 0, 0, 0, -1), (-1, -1, 4, 4, 4, 4), (2, 2, -1, 5, 5, 5, -1)])
"""Three prompts carrying their own blocks, as a decision row lays its blocks out: runs of 2 to 4 tokens,
longer than `PIECES`' pieces, two in the last prompt."""
SCATTERED = (Served(7, {BLOCKS_FIELD: (-1, 7, -1, 7, -1, -1, -1)}),
             Served(6, {BLOCKS_FIELD: (3, -1, -1, -1, 3, -1)}))
"""Blocks whose members are not adjacent, which a layer reads as one block wherever they lie."""
MEDIA = (Served(7, {BLOCKS_FIELD: (-1, 0, 0, -1, -1, -1, -1), "image_groups": (-1, -1, 1, 1, 1, -1, -1)}),
         Served(6, {"image_groups": (-1, 4, 4, 4, -1, -1)}))
"""Prompts carrying an image beside a block, overlapping it, and an image alone."""


def served_blocky(prefix=None, images: bool = False) -> TextGeneration:
    """The lone greedy task over `blocky` a served request is drawn against, under a prefix run if given."""
    decoder = blocky(images).clone(max_seq_len=128)
    return TextGeneration(decoder, decoder.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
                          sampling=Sampling(temperature=0, pad_token_id=0), prefix=prefix)


@attending("reference")
@pytest.mark.parametrize("prefix, serving", [(PREFIX, WHOLE), (PREFIX, PIECES), ("prompt", PIECES)],
                         ids=["first-tokens", "first-tokens-in-pieces", "prompt-in-pieces"])
def test_a_served_prefix_run_scores_what_each_request_scores_alone(prefix, serving):
    """A server prefills each prompt with the blocks the run trained (`with_served_blocks`), so requests of
    several lengths, queued past the slots, draw what the lone task draws and score it as a full forward
    over those blocks does (check 1). A server prefilling in pieces shorter than a block prefills that block
    in one longer piece (`serving_rows.piece_end`), as a layer reads it whole, and the rest of the prompt in
    pieces."""
    label = f"served prefix {prefix} run"
    assert_served_as_exact(served_blocky(prefix), THREE, label, serving=serving, seeds=(SEEDS[label],) * 2)


@attending("reference")
@pytest.mark.parametrize("requests, serving, prefix, images", [
    (CARRIED, WHOLE, None, False), (CARRIED, PIECES, None, False), (CARRIED, PIECES, PREFIX, False),
    (SCATTERED, PIECES, None, False), (MEDIA, PIECES, None, True)],
    ids=["blocks", "blocks-in-pieces", "blocks-over-a-prefix-run", "scattered-in-pieces",
         "images-and-blocks"])
def test_a_served_prompt_carrying_its_groups_scores_what_it_scores_alone(requests, serving, prefix, images,
                                                                          request):
    """A prompt that carries its own groups, blocks or images, has them slotted beside its tokens and kept
    in its row's cache with its keys: requests queued past the slots draw what the lone task draws and score
    it as a full forward over those groups does (check 1). A piece never splits a group, its members
    adjacent or not, and a prompt's own blocks stand over a prefix run's, as `generate` keeps them."""
    label = f"served {request.node.callspec.id}"
    assert_served_as_exact(served_blocky(prefix, images), requests, label, serving=serving,
                           seeds=(SEEDS[label],) * 2)


def test_a_request_whose_block_no_device_has_room_for_fails_and_no_other_waits_on_it():
    """A prompt whose first 200 tokens are one block, which no piece splits, on a device with room for pieces
    of 64 tokens and not for 200: the server fails that request, by the workspace it lacks, and launches no
    step it knows to pass its room (row 19425), and a prompt with no block beside it draws what it draws
    alone. A step that asked again for shorter pieces than the block's would never end, and the plain
    prompt's pieces are cut by its own room, none by the block's."""
    from dew.training.ahead import stand_in_gpus

    decoder = blocky().clone(max_seq_len=512)
    lone = TextGeneration(decoder, decoder.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    blocked, plain = ([1 + (at * step) % (VOCAB - 1) for at in range(300)] for step in (3, 5))
    held = ModelInputs(np.asarray([blocked], np.int32),
                       {BLOCKS_FIELD: np.where(np.arange(300) < 200, 0, -1)[None].astype(np.int32)})

    def serving() -> Server:
        return Server.from_task(lone, slots=2, capacity=512, cache=PagedKV(page_size=16, pages=64))

    roomy = serving()
    limit = sum(admission_bytes(roomy, 1, width, (BLOCKS_FIELD,)) for width in (64, 200)) // 2
    with stand_in_gpus(jax.devices()[:1], limit, share=1.0):
        server = serving()
        tickets = [server.submit(prompt, NEW, key=key) for key, prompt in enumerate((held, plain))]
        server.run()
    with pytest.raises(MemoryError):
        tickets[0].result()
    assert not any(call.size.fields for call in server._calls.values() if call.size is not None)
    assert_same_draws(tickets[1].result(), lone([plain], NEW, key=1))


def blocked_prompt(length: int, block: int, step: int) -> ModelInputs:
    """A prompt of `length` tokens, `step` apart, whose first `block` are one block."""
    tokens = 1 + (np.arange(length) * step) % (VOCAB - 1)
    return ModelInputs(tokens[None].astype(np.int32),
                       {BLOCKS_FIELD: np.where(np.arange(length) < block, 0, -1)[None].astype(np.int32)})


def test_a_server_prepares_the_pieces_a_prompts_block_makes():
    """A prompt whose first 200 tokens are one block, prefilled 64 tokens a piece: the piece that holds the
    block runs its 200 whole and the next goes on from there. `Server.prepare` given the prompt compiled the
    steps of those pieces, so serving it compiles none, and it draws what it draws alone."""
    from process_support import compiled_while

    decoder = blocky().clone(max_seq_len=512)
    lone = TextGeneration(decoder, decoder.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    server = Server.from_task(lone, slots=2, capacity=512, admission=1, chunk=64,
                              cache=PagedKV(page_size=16, pages=64))
    held = blocked_prompt(300, 200, 3)
    server.prepare([held])
    with compiled_while(Server, "step") as compiled:
        ticket = server.submit(held, NEW, key=0)
        server.run()
    assert not compiled, compiled
    assert_same_draws(ticket.result(), lone(held, NEW, key=0))


def test_a_block_goes_unpadded_where_its_devices_have_no_room_to_pad_it():
    """A block of 200 tokens in a server that prefills 64 a piece, on a device with room for a step of 200
    tokens and not for one padded to 256: the block runs at its own 200, and the request draws what it draws
    alone, where it failed for want of room its padding took."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.training.ahead import stand_in_gpus

    decoder = blocky().clone(max_seq_len=512)
    lone = TextGeneration(decoder, decoder.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
                          sampling=Sampling(temperature=0, pad_token_id=0))

    def serving() -> Server:
        return Server.from_task(lone, slots=2, capacity=512, chunk=64, cache=PagedKV(page_size=16, pages=64))

    def needs(width: int) -> int:
        size = AdmittedSize(1, Piece(width), (BLOCKS_FIELD,))
        roomy._room(size)
        return sum(roomy._over.placed[size])

    roomy, held = serving(), blocked_prompt(300, 200, 3)
    assert needs(200) < needs(256)
    with stand_in_gpus(jax.devices()[:1], (needs(200) + needs(256)) // 2, share=1.0):
        server = serving()
        ticket = server.submit(held, NEW, key=0)
        server.run()
    assert 200 in {call.size.piece.width for call in server._calls.values() if call.size is not None}
    assert_same_draws(ticket.result(), lone(held, NEW, key=0))


@pytest.mark.mesh(devices=3)
def test_a_row_that_fits_its_prefill_mesh_waits_on_no_other_rows_piece():
    """A prompt going on 64 tokens a piece over a long row, and one that begins with a block of 200, on a
    prefill mesh with room for either and not for a step of both, as wide as the one and over the slots of the
    other: each goes in a step of its own and draws what it draws alone. Judged by the two together, even one
    a step, both failed for want of room."""
    from dew.inference.serving_kernel import AdmittedSize, Piece
    from dew.training import MeshSpec
    from dew.training.ahead import stand_in_gpus

    decoder = blocky().clone(max_seq_len=1024)
    lone = TextGeneration(decoder, decoder.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    apart = jax.devices()[1:3]
    server = Server.from_task(lone, slots=2, capacity=1024, admission=2, chunk=64,
                              cache=PagedKV(page_size=16, pages=160),
                              prefill_mesh=MeshSpec(fsdp=2).build(apart))
    going_on = server.submit([1 + at % (VOCAB - 1) for at in range(900)], NEW, key=0)
    while not any(row.prefilled > 512 for row in server._rows.values()):
        server.step()

    def needs(piece: Piece, *fields: str) -> int:
        size = AdmittedSize(1, piece, fields)
        server._room(size)
        return sum(server._over.placed[size])

    each = max(needs(Piece(64, 1024, continues=True)), needs(Piece(256, 256), BLOCKS_FIELD))
    both = needs(Piece(256, 1024, continues=True), BLOCKS_FIELD)
    assert each < both
    held = blocked_prompt(300, 200, 3)
    with stand_in_gpus(apart, (each + both) // 2, share=1.0):
        blocked = server.submit(held, NEW, key=1)
        server.run()
    assert_same_draws(blocked.result(), lone(held, NEW, key=1))
    assert_same_draws(going_on.result(), lone([[1 + at % (VOCAB - 1) for at in range(900)]], NEW, key=0))


def test_two_prompts_alike_but_in_what_their_groups_are_each_run_their_own_step():
    """A prompt of image groups and one of block groups, alike in every shape, through one server (rows 19421,
    19463): each kind is admitted by its own step's program, kept as its own, compiled for the larger pool the
    rows grow to while they draw, and run again there by a second prompt of each with none compiled; and each
    request draws what it draws alone. A server that kept its steps by their shapes held one of the two."""
    from process_support import compiled_on_this_thread

    from dew.inference.serving_caches import SHARED_PAGES_FROM

    capacity, length = 2 * SHARED_PAGES_FROM, SHARED_PAGES_FROM - 8
    decoder = blocky(images=True).clone(max_seq_len=capacity)
    lone = TextGeneration(decoder, decoder.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    server = Server.from_task(lone, slots=2, capacity=capacity, decode_steps=4, admission=1)
    assert isinstance(server.rows, PagedRows)
    (pool,) = server.rows.pages
    begun = pool.count

    def grouped(field: str, seed: int) -> ModelInputs:
        tokens = np.random.default_rng(seed).integers(1, VOCAB, (1, length)).astype(np.int32)
        return ModelInputs(tokens, {field: np.where(np.arange(length) < 9, 0, -1)[None].astype(np.int32)})

    def drawn(seed: int, *, growing: bool = False) -> None:
        prompts = [grouped(field, seed + at) for at, field in enumerate(("image_groups", BLOCKS_FIELD))]
        tickets = [server.submit(prompt, 24, key=key) for key, prompt in enumerate(prompts)]
        if growing:
            # Both seated, one a step, hold the pool whole: its next size, compiled behind them, is ready.
            server.step()
            server.step()
            assert server._ahead is not None
            server._ahead[2].result()
        server.run()
        for key, (ticket, prompt) in enumerate(zip(tickets, prompts, strict=True)):
            assert_same_draws(ticket.result(), lone(prompt, 24, key=key))

    drawn(0, growing=True)
    assert pool.count > begun and not server.preempted
    kinds = [call.size.fields for call in server._calls.values() if call.size is not None]
    assert set(kinds) == {("image_groups",), (BLOCKS_FIELD,)}
    with compiled_on_this_thread() as compiled:
        drawn(2)
    assert not [name for name in compiled if "step" in name], compiled


LONG_BLOCK, SHORT_BLOCK = (-1, 0, 0, 0, 0, 0, -1, -1), (-1, 0, 0, 0, -1, -1, -1, -1)
"""Two layouts of one eight-token prompt whose block reaches a different last token."""
REACHING = (-1, 2, -1, -1, -1, -1, -1, -1, 2, -1, -1, -1)
"""A block of the second and ninth tokens, so its first member reads what the ninth reads, the sixth too."""


@attending("reference")
@pytest.mark.parametrize("requests, prefix, hits", [
    ((Served(8, {BLOCKS_FIELD: LONG_BLOCK}), Served(8, {BLOCKS_FIELD: SHORT_BLOCK}),
      Served(8, {BLOCKS_FIELD: LONG_BLOCK})), None, (0, 0, 4)),
    ((Served(12, {BLOCKS_FIELD: REACHING}), Served(12, {BLOCKS_FIELD: REACHING}, flipped=(6,)),
      Served(12, {BLOCKS_FIELD: REACHING})), None, (0, 0, 8)),
    ((Served(9), Served(10)), 8, (0, 8))],
    ids=["blocks-alike", "scattered-reach", "prefix-run-lengths"])
def test_a_prefix_page_is_shared_only_between_prompts_whose_groups_agree(requests, prefix, hits):
    """A prompt's prefix pages are named under its groups and its tokens up to its last grouped one
    (`_Row.salt`), as a token's keys read its whole group and what each member reads: a prompt of the same
    tokens whose block ends sooner prefills its own pages, as does one changed only at an ungrouped token
    a later member reads, while one that agrees through its last grouped token reads the first's full pages,
    a prefix run's prompts of several lengths alike, its resumed piece starting inside a group. Each scores
    what it scores alone (check 1)."""
    label = f"shared pages {hits}"
    assert_served_as_exact(served_blocky(prefix), requests, label, serving=SHARED, hits=hits,
                           seeds=(SEEDS[label],) * 2)


def chunked(size: int, *, unchunked: bool = False):
    """A decoder whose block-reading kind cuts its attention into chunks of `size` places, with a second
    block-reading kind that has no chunk beside it when `unchunked`."""
    kinds = {"chunked": {"mixer": AttentionMixer(bidirectional_blocks=True), "chunk": size}}
    if unchunked:
        kinds["whole"] = {"mixer": AttentionMixer(bidirectional_blocks=True)}
    return model(TINY_DECODER["num_layers"], **kinds)


UNPACKED_BLOCKS = np.broadcast_to(np.where(np.arange(ROW) < PREFIX, 1, -1).astype(np.int32), (BATCH, ROW))
"""Each unpacked row's blocks under `PREFIX`: its first tokens, one block."""


@attending("reference")
def test_a_prefix_run_trains_and_serves_through_a_wrapper_of_a_block_reading_decoder():
    """A wrapper answers for its decoder's block reading (`DecoderWrapper`): its prefix run is built, scored
    as the bare decoder's objective scores it (check 1, float64 from the widened decoder), and served the
    draws the bare decoder's task serves."""
    decoder = blocky()
    wrapper = wrapped(decoder)
    objective = LMObjective(wrapper, SEQ, prefix=PREFIX)
    bare = LMObjective(decoder, SEQ, prefix=PREFIX)
    wide = LMObjective(decoder.clone(dtype=jnp.float64), SEQ, prefix=PREFIX)
    draw = model_draw(wrapper, (BATCH, ROW), VOCAB)

    def language_model(variables):
        return {"params": variables["params"][wrapper.wraps]}

    def scored(scorer, variables, tokens):
        batch = batch_text({TEXT_KEY: tokens, "text_block_groups": UNPACKED_BLOCKS})
        scores = scorer.token_scores(variables, batch)
        return scores.losses, scores.weights

    def reference(variables, tokens):
        return scored(bare, language_model(variables), tokens)

    def truth(variables, tokens):
        return scored(wide, language_model(variables), tokens)

    def dew(variables, tokens):
        return scored(objective, variables, tokens)
    assert_as_exact(dew, reference, draw, "wrapped prefix run loss", seeds=SEEDS["wrapped prefix run loss"],
                    truth_fn=truth)
    variables = wrapper.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    prompt = np.asarray([[3, 1, 4, 1, 5]])
    sampling = Sampling(temperature=0, pad_token_id=0)
    served = TextGeneration(wrapper, variables, sampling=sampling, prefix=PREFIX)
    alone = TextGeneration(decoder, language_model(variables), sampling=sampling, prefix=PREFIX)
    expected = alone(prompt, NEW, key=0).host().tokens
    np.testing.assert_array_equal(served(prompt, NEW, key=0).host().tokens, expected)


def test_a_shared_prefix_page_inside_a_block_is_reused_only_with_a_block_of_the_same_tokens():
    """A paged server reuses a prefix page only where the page's keys read the same block: a later request
    whose block holds the same tokens shares its pages, and one whose first page holds the same tokens under
    another block shares none. Each draws what it draws alone."""
    decoder = blocky().clone(max_seq_len=128)
    variables = decoder.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    task = TextGeneration(decoder, variables, sampling=Sampling(temperature=0, pad_token_id=0), prefix=8)
    server = Server.from_task(task, slots=2, capacity=64,
                              cache=PagedKV(page_size=4, pages=40, prefix_cache=True))
    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14],
               [1, 2, 3, 4, 20, 21, 22, 23, 24]]
    reused, tickets = [], []
    for prompt in prompts:
        before = server.prefix_hits
        tickets.append(server.submit(prompt, NEW, key=0))
        server.run()
        reused.append(server.prefix_hits - before)
    assert reused[0] == 0 and reused[1] > 0 and reused[2] == 0
    for ticket, prompt in zip(tickets, prompts, strict=True):
        lone = task(np.asarray([prompt]), NEW, key=0).host().tokens
        np.testing.assert_array_equal(ticket.result().host().tokens, lone)


CONTEXT = 5
"""The context ids of each harness row, its continuation the rest."""


def harness_batches(ids, xp=np) -> list[list[tuple]]:
    """Two batches of requests `(context, continuation)` from one drawn row `ids` of `ROW` ids (in `xp`),
    each with a request of the row's length that shares nothing, its window's width: the continuation's
    halves after the context, which share it once (`ForkedRows`, its blocks inside it); and the first half
    beside a request whose context differs at its last id, alike up to there: under a prompt's block, which
    their contexts' last ids lie inside, they share none of it (`token_keys`), under a shorter prefix's
    their ids before it."""
    context, rest = ids[:CONTEXT], ids[CONTEXT:]
    other = xp.concatenate([context[:-1], (context[-1:] + 1) % VOCAB])
    alone = ((context + 1) % VOCAB, rest)
    return [[alone, (context, rest[:2]), (context, rest[2:])],
            [alone, (context, rest[:2]), (other, rest[:1])]]


@attending("reference")
@pytest.mark.parametrize("prefix", [PREFIX, "prompt"])
def test_a_prefix_runs_harness_scores_a_continuation_as_its_generation_reads_it(prefix):
    """lm-eval's likelihood of a prefix run's continuation is read through the blocks a server makes of
    its context (`served_blocks`), each continuation token in none, requests alike up to a block's end
    sharing that context once (`ForkedRows`) and none of a block they differ inside (`token_keys`): on par
    from float64 with an explicit forward of the decoder over each request whole and its blocks (check 1),
    where a causal read of the context, which the run's generation never makes, is far off."""
    from dew.data.text import ByteTokenizer
    from dew.eval.harness import DewLM, _scoring_inputs
    from dew.inference.tasks import RunProcessor
    from dew.objectives.lm.objective import LMObjective

    decoder = blocky()
    assert LMObjective(decoder, 1).shares_prefixes()
    wide = decoder.clone(dtype=jnp.float64)
    draw = model_draw(decoder, (1, ROW), VOCAB)
    def forked(requests) -> bool:
        _, forks = _scoring_inputs([[*context.tolist(), *rest.tolist()] for context, rest in requests],
                                   [len(context) for context, _ in requests], prefix, share=True,
                                   size=len(requests))
        return forks.coordinates.forks is not None

    shared, split = harness_batches(np.arange(ROW))
    assert forked(shared) and forked(split) == (prefix != "prompt")

    def explicit(model):
        def scored(variables, ids):
            found = []
            for context, rest in (request for batch in harness_batches(ids[0], jnp) for request in batch):
                tokens = jnp.concatenate([context, rest]).astype(jnp.int32)[None]
                given = np.arange(tokens.shape[1])[None] < len(context)
                blocks = jnp.asarray(np.where(given, served_blocks(given, prefix), -1), jnp.int32)
                logits = model.apply(variables, tokens[:, :-1], block_groups=blocks[:, :-1])
                picked = jnp.take_along_axis(jax.nn.log_softmax(logits), tokens[:, 1:, None], axis=-1)[..., 0]
                found.append(picked[0, len(context) - 1:].sum())
            return jnp.stack(found)
        return scored

    @as_given
    def harness(variables, ids):
        task = TextGeneration(decoder, variables, RunProcessor(ByteTokenizer()), prefix=prefix)
        scores = [score for batch in harness_batches(np.asarray(ids)[0])
                  for score in DewLM(task, batch_size=len(batch))._loglikelihood_tokens(
                      [(None, context.tolist(), rest.tolist()) for context, rest in batch])]
        return np.asarray([value for value, _ in scores], np.float32)

    label = f"prefix {prefix} harness likelihood"
    assert_as_exact(harness, explicit(decoder), draw, label, seeds=SEEDS[label], truth_fn=explicit(wide))
