"""A compile's live profile (`dew.training.memory.LiveProfile`): the bytes its schedule holds at its peak, of
the buffers a rung would keep, as the heap simulation counts the memory it occupies, and what a place of
the fit ladder frees of it (`dew.training.planning.priced`)."""

import jax
import jax.numpy as jnp
import pytest

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.protocols import COPIES_SCOPE, HEAD_SCOPE, UPDATE_SCOPE, WHOLE_LOGITS, RecomputeStatement
from dew.training.live_buffers import LiveInterval
from dew.training.memory import Held, LiveProfile, LiveSet
from dew.training.planning import FitSearch, Rung, priced

FORWARD = "jit(step)/jvp(Model)/dew_rung/dot_general"
BACKWARD = "jit(step)/transpose(jvp(Model))/dot_general"
HEAD = f"jit(step)/jvp(Head)/{HEAD_SCOPE}/dot_general"


def held(size, start, end, buffer, storage=None, *, scaled=False, residual=False, trace=0, op_name=FORWARD,
         names=(), shape=(), until=None, stack=None):
    stored = buffer if storage is None else storage
    return Held(size, op_name, names, scaled, residual, trace, start, end, buffer, stored, shape, until,
                stack)


def interval(size, start, end, buffer, *, trace=0, timeline=0, op_name=FORWARD, uses=(), storage=None,
             names=(), stack=None, filling=False):
    return LiveInterval(bytes=size, shape=(size,), dtype="u8", kind="temporary", instruction=f"i{buffer}",
                        op_name=op_name, source="", names=names, stack=stack, filling=filling,
                        allocation=trace, trace=trace,
                        timeline=timeline, uses=uses, whole=True, complete=True, start=start, end=end,
                        buffer=buffer, storage=buffer if storage is None else storage, charged=True)


def test_the_peak_is_the_most_the_schedule_holds_at_once():
    """Buffers live over overlapping positions add; apart, the larger stands; an interval is half-open, so
    one freed where another starts is not held beside it."""
    profile = LiveProfile((held(10, 0, 4, 0), held(7, 2, 6, 1), held(30, 6, 8, 2)))
    assert profile.peak() == 30
    assert profile.peak(lambda buffer: buffer.buffer != 2) == 17


def test_a_storage_holds_the_most_its_live_buffers_hold_once():
    """Two buffers in one storage (an in-place fusion's output over its operand) hold its bytes once;
    dropping one frees the storage only where no buffer kept in it is live; a smaller buffer reusing a
    storage freed before it holds its own bytes there, not the first one's."""
    profile = LiveProfile((held(8, 0, 4, 0), held(8, 2, 6, 1, storage=0), held(5, 1, 3, 2)))
    assert profile.peak() == 13
    assert profile.peak(lambda buffer: buffer.buffer != 0) == 13
    assert profile.peak(lambda buffer: buffer.buffer == 2) == 5
    reused = LiveProfile((held(8, 0, 2, 0), held(3, 2, 4, 1, storage=0), held(4, 3, 5, 2)))
    assert reused.peak() == 8
    assert reused.peak(lambda buffer: buffer.buffer != 0) == 7


def test_a_split_divides_the_bytes_a_microbatchs_rows_scale():
    """At a split of four, a buffer the batch's rows scale holds a quarter of its bytes (rounded up), every
    other buffer its whole."""
    profile = LiveProfile((held(40, 0, 2, 0, scaled=True), held(6, 0, 2, 1)))
    assert profile.peak(split=4) == 16


def test_a_rung_frees_what_its_peak_falls_by_wherever_the_peak_then_stands():
    """A step whose peak is its layers' backward, its forward's activations live through it, and whose head
    peaks apart: a rung dropping the activations frees what the peak falls by to the head's, not the
    activations' bytes at the old peak, which `LiveSet.frees` reads where the compile states its profile
    (the 4B decoder's peak moved from its layers' backward to its head); a rung drops residuals alone, never
    the head's own values or a backward's temporaries."""
    profile = LiveProfile((held(50, 4, 10, 0, names=("mlp",), residual=True),
                           held(40, 6, 8, 1, op_name=BACKWARD), held(55, 1, 3, 2, op_name=HEAD)))
    assert profile.peak() == 90
    assert profile.frees(lambda op_name, names: "mlp" in names) == 90 - 55
    assert profile.frees(lambda op_name, names: True) == 90 - 55
    at_peak = LiveSet(0, 0, ((50, FORWARD, ("mlp",)), (40, BACKWARD, ())))
    assert at_peak.frees(lambda op_name, names: "mlp" in names) == 50
    profiled = LiveSet(0, 0, at_peak.made, profile)
    assert profiled.frees(lambda op_name, names: "mlp" in names) == 35


def test_a_residual_is_a_forward_value_live_into_the_backward():
    """Read off a compile's intervals, a forward's value freed before the backward makes its first buffer
    is its own scratch, which a rung recomputing the forward makes again, and frees none of the peak; one
    made before it and live past it is a residual the rung drops; a forward replayed after the backward
    began is scratch unless its own pullback reads it while it holds it (a resident transaction's), and a
    read past its interval is another call's, none of its own."""
    profile = LiveProfile.of((interval(30, 0, 3, 0), interval(20, 3, 6, 1),
                              interval(25, 4, 6, 2, op_name=BACKWARD),
                              interval(5, 5, 7, 3, uses=((9, BACKWARD),)),
                              interval(8, 5, 9, 4, uses=((8, BACKWARD),))), frozenset())
    assert profile is not None
    assert [buffer.residual for buffer in profile.held] == [False, True, False, False, True]
    assert profile.most == 58
    assert profile.frees(lambda op_name, names: True) == 58 - 38


def test_a_residual_is_held_through_its_forwards_reads_before_the_backward():
    """A residual a rung recomputes is made and read by its forward all the same: held through its forward's
    last read before the backward began (`LiveInterval.uses`, `Held.until`), where it shares the forward's
    peak with its scratch dropping it frees none of that peak; read last before the scratch, it frees the
    scratch's share of it; a read named the forward's at or past the backward's start is the backward's."""
    def profile(read: int) -> LiveProfile:
        found = LiveProfile.of((interval(100, 0, 6, 0, uses=((read, FORWARD), (5, BACKWARD))),
                                interval(70, 1, 3, 1), interval(10, 4, 6, 2, op_name=BACKWARD)), frozenset())
        assert found is not None
        return found

    assert profile(2).most == profile(0).most == profile(4).most == 170
    assert profile(2).frees(lambda op_name, names: True) == 0
    assert profile(0).frees(lambda op_name, names: True) == 170 - 100
    assert profile(4).frees(lambda op_name, names: True) == 170 - 100


def test_a_residual_read_by_an_op_of_no_name_is_held_to_its_end():
    """A residual a read of no op name reads (a fusion whose computation names none: no phase told of it)
    is held to its interval's end, as one read placed nowhere: freeing it at its forward's last named read
    would credit a release the compile may not make (train 1406); read by its forward alone, it frees the
    scratch's share."""
    def profile(uses) -> LiveProfile:
        found = LiveProfile.of((interval(100, 0, 6, 0, uses=uses), interval(70, 1, 3, 1),
                                interval(10, 4, 6, 2, op_name=BACKWARD)), frozenset())
        assert found is not None
        return found

    assert profile(((0, FORWARD), (5, BACKWARD))).frees(lambda op_name, names: True) == 170 - 100
    assert profile(((0, FORWARD), (2, ""), (5, BACKWARD))).frees(lambda op_name, names: True) == 0


def test_a_replayed_residual_is_held_through_its_forwards_last_read():
    """A forward replayed after the backward began (a resident transaction's) makes the value its own
    pullback reads all the same, and a rung recomputing it holds it until that forward last reads it
    (`LiveInterval.uses`, `Held.until`): where it shares the replay's peak with its scratch, dropping it
    frees none of that peak; read last before the scratch, it frees the scratch's share of it."""
    def profile(read: int) -> LiveProfile:
        found = LiveProfile.of((interval(10, 0, 1, 0, op_name=BACKWARD),
                                interval(100, 1, 7, 1, uses=((read, FORWARD), (6, BACKWARD))),
                                interval(70, 2, 4, 2), interval(10, 5, 7, 3, op_name=BACKWARD)), frozenset())
        assert found is not None
        return found

    assert profile(3).most == profile(1).most == 170
    assert profile(3).frees(lambda op_name, names: True) == 0
    assert profile(1).frees(lambda op_name, names: True) == 170 - 100


def test_a_heaps_pages_hold_their_buffers_together_and_heaps_apart_read_no_profile():
    """A heap's pages copy one trace (`LiveInterval.timeline`): their buffers live at one position add. Two
    heaps XLA simulates apart order their positions on no common clock, so no profile is read of them."""
    pages = LiveProfile.of((interval(100, 0, 4, 0), interval(90, 0, 4, 1, trace=1)), frozenset())
    assert pages is not None and pages.most == 190
    apart = (interval(100, 0, 4, 0), interval(90, 0, 4, 1, trace=1, timeline=1))
    assert LiveProfile.of(apart, frozenset()) is None


class Remat:
    """A module stating that its rung recomputes every value its blocks' forward makes."""

    def recompute_statement(self) -> RecomputeStatement:
        return RecomputeStatement("dew_rung", frozenset())


def rung(modules=(), tile=None, *, fused=False, narrow=True) -> Rung:
    return Rung(modules, tile, fused=fused, xla_defaults=False, narrow=narrow)


START = rung()


def tiled(held: int):
    """A head policy whose tile holds `held` bytes whatever the logits and tile."""
    return lambda whole, tile, fused, itemsize: held


def test_a_stack_a_place_recomputes_is_built_nowhere_where_the_forward_reads_it_nowhere():
    """A scan's stack is one stack in each buffer holding it (`Held.stack`): the zeros its loop fills (40
    bytes over 0-4), each step's write into them in place (3-8) and the loop's value the backward reads
    (7-14), of which only the last is a residual. A place recomputing it builds none of them where the
    forward reads the stack nowhere past its loop, so the forward loop's peak beside its scratch (70) goes
    with it, the jump's price (`priced`) and the remat order's (`LiveSet.frees`) alike (row 12463: a cold 4B
    start's remat places priced at 37.8 GiB of its 180.2 GiB miss, its forward loop holding 167 GiB of its
    stacks' in-loop values); where any op but the backward's reads it past its loop, the loop builds it all
    the same (review of row 12463)."""

    def profile(*read: tuple[int, str]) -> LiveProfile:
        loop = (7, 1)
        found = LiveProfile.of((
            interval(40, 0, 4, 0, stack=loop, filling=True),
            interval(40, 3, 8, 1, storage=0, stack=loop, filling=True),
            interval(40, 7, 14, 2, storage=0, names=("mlp",), stack=loop, uses=(*read, (11, BACKWARD))),
            interval(30, 2, 9, 3), interval(50, 10, 13, 4, op_name=BACKWARD)), frozenset())
        assert found is not None
        return found

    unread = profile()
    assert [buffer.residual for buffer in unread.held] == [False, False, True, False, False]
    assert unread.most == 90
    assert unread.frees(lambda op_name, names: "mlp" in names) == 90 - 50
    assert priced(rung((Remat(),)), START, unread, 0, None) == 90 - 50
    assert LiveSet(0, 0, (), unread).frees(lambda op_name, names: "mlp" in names) == 90 - 50
    # A place keeping the stack keeps every buffer of it.
    assert unread.frees(lambda op_name, names: False) == 0
    # Read past its loop by the forward, before the backward's start or after it, or by the update, it is
    # built all the same, held through its last such read: the forward's at 9 frees its span past it (the
    # peak then the forward loop's, 70); one inside the backward, the forward's or the update's, holds it
    # beside the backward's scratch (90; train 1497's F2: 70), as an op no phase is told of does.
    update = f"jit(step)/{UPDATE_SCOPE}/mul"
    assert [profile(read).frees(lambda op_name, names: "mlp" in names)
            for read in ((9, FORWARD), (12, FORWARD), (12, update), (12, ""))] == [90 - 70, 0, 0, 0]
    # Its zeros made before an early backward buffer and live past it, a residual its loop alone reads,
    # neither ask for the stack nor drop it: a place dropping the zeros' name and keeping the output's
    # keeps it whole (review of row 12463).
    def early(zeros: tuple[str, ...], scratch: tuple[int, int, int], later: int) -> LiveProfile:
        found = LiveProfile.of((
            interval(40, 0, 4, 0, names=zeros, stack=(7, 1), filling=True),
            interval(40, 3, 8, 1, storage=0, stack=(7, 1), filling=True),
            interval(40, 7, 14, 2, storage=0, names=("mlp",), stack=(7, 1), uses=((11, BACKWARD),)),
            interval(scratch[0], scratch[1], scratch[2], 3), interval(1, 1, 13, 4, op_name=BACKWARD),
            interval(later, 10, 13, 5, op_name=BACKWARD)), frozenset())
        assert found is not None and found.held[0].residual
        return found

    unread = early((), (30, 2, 9), 50)
    assert unread.frees(lambda op_name, names: "mlp" in names) == unread.most - 51
    # Its zeros held whole beside the scratch they meet before the stack's first write (71), not cut where
    # their name is dropped (review of row 12463: 61).
    saved = early(("attn",), (30, 2, 3), 20)
    assert saved.most == 71 and saved.frees(lambda op_name, names: "attn" in names) == 0


def test_a_whole_heads_tile_frees_its_logits_and_holds_its_tile_where_they_were():
    """A place tiling a head the start held whole drops the whole head's buffers (`HEAD_SCOPE`) and holds
    its tile over the positions they held: where the head's phase is the peak (100) and the layers' is
    apart (80), a 10-byte tile frees 20, the peak then the layers'; a tile or fusion change of a head
    already tiled, or a head policy that prices no tile, is priced by none."""
    profile = LiveProfile((held(100, 0, 3, 0, op_name=HEAD, names=(WHOLE_LOGITS,), shape=(64, 512)),
                           held(80, 3, 6, 1)))
    assert priced(rung(tile=(16, 128), fused=True), START, profile, 0, tiled(10)) == 20
    assert priced(rung(tile=(16, 128)), START, profile, 0, tiled(90)) == 10
    assert priced(rung(tile=(16, 128)), START, profile, 0, lambda whole, tile, fused, itemsize: None) is None
    assert priced(rung(tile=(16, 128)), rung(tile=(16, 128), fused=True), profile, 0, tiled(10)) is None


def test_a_place_frees_each_buffer_once_and_the_copies_bank_where_it_drops_them():
    """A place recomputing the forward and reading no narrow copies frees each buffer once: a residual its
    span past its forward's last read of it, the copies' casts (`COPIES_SCOPE`) whole, made by no step that
    reads none, and their bank among the step's arguments; a place reading copies the start read none of is
    priced by none."""
    casts = f"jit(step)/{COPIES_SCOPE}/convert"
    profile = LiveProfile((held(64, 2, 6, 0, residual=True, until=3),
                           held(16, 1, 6, 1, op_name=casts, residual=True),
                           held(8, 4, 6, 2, op_name=BACKWARD)))
    assert priced(rung((Remat(),), narrow=False), START, profile, 32, None) == 88 - 64 + 32
    assert priced(START, rung(narrow=False), profile, 0, None) is None


def test_a_finer_split_frees_its_rows_share_beside_what_the_place_drops():
    """Priced at twice the microbatches its profile read, a place frees half of each buffer a microbatch's
    rows scale."""
    profile = LiveProfile((held(64, 0, 6, 0), held(40, 0, 6, 1, scaled=True)))
    assert priced(START, START, profile, 0, None, ratio=2) == 104 - (64 + 20)


def test_a_heads_tile_holds_what_its_route_holds():
    """A head tiled unfused holds a tile of its tokens by its columns' width over its chunks; fused, a chunk
    of its tokens over every column it scores, its whole logits' bytes a logit (4 at float32, 8 at
    float64, never fewer than float32's: a tile forms them so). Where its backward's exact float32 products
    take the logits' cotangent in bf16 parts (`cotangent_operand_bytes`: a float32 model at its default
    precision, three parts, 12 bytes a logit), an unfused tile holds them beside its logits and a fused
    chunk in their place (#5015: 16 and 12 bytes a logit at each route's peak); a head whose product rounds
    its operands to bf16 (`rounds_to_bf16`) or float64 logits take none. A fused head whose whole head's
    columns were a split of what it scores, its tokens then its group's gathered, is priced by none. A head
    scoring fewer columns than its table's rows (Inkling 2's 200058 of 201024, `output_vocab`) is priced at
    those columns (train 1406)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective

    def objective(**options):
        model = CausalTransformer(vocab_size=65536, emb_features=8, num_layers=1, num_heads=1,
                                  mlp_features=16, max_seq_len=8, **options)
        return LMObjective(model, seq_len=8, head_chunks=16)

    # The bf16 algorithm stated, as a bf16 model's head takes it at the default precision where bf16 dots run
    # (`operand_precision`: an H100's), whatever this host runs.
    whole = objective()
    rounded = objective(dtype=jnp.bfloat16, precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32)
    assert traced_tile(whole, (4096, 65536), fused=False, itemsize=4) == (4 + 12) * 1024 * 4096
    assert traced_tile(whole, (4096, 32768), fused=False, itemsize=4) == (4 + 12) * 1024 * 2048
    assert traced_tile(whole, (4096, 65536), fused=True, itemsize=4) == 12 * 1024 * 65536
    assert traced_tile(whole, (4096, 65536), fused=True, itemsize=8) == 8 * 1024 * 65536
    assert traced_tile(rounded, (4096, 65536), fused=False, itemsize=4) == 4 * 1024 * 4096
    assert traced_tile(rounded, (4096, 65536), fused=True, itemsize=4) == 4 * 1024 * 65536
    # A tile's logits at least float32's, whatever the whole head held (a single GPU's bf16 logits).
    assert traced_tile(rounded, (4096, 65536), fused=False, itemsize=2) == 4 * 1024 * 4096
    assert traced_tile(whole, (4096, 32768), fused=True, itemsize=4) is None
    scoring = objective(output_vocab=65000)
    assert traced_tile(scoring, (4096, 65000), fused=True, itemsize=4) == 12 * 1024 * 65000
    assert traced_tile(scoring, (4096, 65536), fused=True, itemsize=4) is None


def traced_product(objective, *, rows: int = 1, stored=None):
    """The product `objective`'s head took as its loss traced over a batch of `rows` rows, over its model's
    own variables' shapes, each as `stored` holds it where given (`head_products`, as a fit search's
    lowering observes it)."""
    from dew.batch import TEXT_KEY
    from dew.objectives.base import Step
    from dew.objectives.lm.chunked import head_products

    variables = jax.eval_shape(objective.model.init, jax.random.key(0), jnp.ones((1, 8), jnp.int32))
    if stored is not None:
        variables = jax.tree_util.tree_map_with_path(stored, variables)
    batch = {TEXT_KEY: jnp.zeros((rows, 9), jnp.int32)}
    step = Step(step=jnp.asarray(0), key=jax.random.key(1), ema=None)
    return head_products(lambda: jax.eval_shape(lambda held: objective.loss(held, batch, step), variables))[1]


def traced_tile(objective, whole: tuple[int, int], *, fused: bool, itemsize: int, stored=None) -> int | None:
    """What `objective`'s head tiled at (1024, 8192) holds where its whole logits were `whole`, priced by the
    product its head took where its loss traced (`traced_product`)."""
    return objective.tiled_logits(whole, (1024, 8192), fused=fused, itemsize=itemsize,
                                  product=traced_product(objective, stored=stored))


@pytest.mark.parametrize(("outer", "inner", "parts"),
                         [("bf16", "float32", 12), ("float32", "bf16", 0), ("float32", "stored bf16", 12)])
def test_a_wrapped_decoders_tile_is_priced_by_the_product_its_own_head_takes(outer, inner, parts):
    """A multimodal wrapper over a decoder, each at its own compute dtype and precision: its unfused tile is
    priced by the product the decoder's head took where its loss traced (`head_product`), the wrapper's own
    policy and what the head stores none of it: a bf16 wrapper at the bf16 algorithm over a float32 decoder
    at its default precision holds the cotangent's bf16 parts (12 bytes a logit beside its 4), a float32
    wrapper over a bf16 decoder at the bf16 algorithm none (train 1572 F2: priced by the wrapper's, the
    first was quoted none of them), and a decoder that states no compute dtype, its head's rows stored in
    bf16 and its states float32, on an H100 at JAX's default precision, holds them: its product takes the
    states' float32, exact (train 1578 F3: priced by the stored rows' bf16, the bf16 algorithm's, it was
    quoted none of them), as the loss's trace took it (`head_products`)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels.generation import assumed
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import GemmaProjector, SiglipVision
    from dew.objectives.lm import LMObjective

    def policy(name: str) -> dict:
        rounded = {"dtype": jnp.bfloat16, "precision": jax.lax.DotAlgorithmPreset.BF16_BF16_F32}
        return {"bf16": rounded, "float32": {"dtype": jnp.float32}}.get(name, {"tie_embeddings": False})

    def stored(path, leaf):
        # Where the decoder states no compute dtype, its head's rows stored in bf16 (the rest float32).
        rows = inner == "stored bf16" and "lm_head" in jax.tree_util.keystr(path)
        return jax.ShapeDtypeStruct(leaf.shape, jnp.bfloat16) if rows else leaf

    decoder = CausalTransformer(vocab_size=65536, emb_features=8, num_layers=1, num_heads=1, mlp_features=16,
                                max_seq_len=8, **policy(inner))
    model = MultimodalTransformer(decoder, SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1,
                                                        num_heads=2, image_size=8, patch_size=4),
                                  GemmaProjector(text_width=8, patches_per_side=2, tokens_per_side=1),
                                  family="gemma3", image_token_id=1, **policy(outer))
    objective = LMObjective(model, seq_len=8, head_chunks=16)
    # A user's run multiplies at JAX's default precision, where a bf16 product at none stated takes the
    # bf16 algorithm (`operand_precision`), not the suite's 'highest' (`lane_environment`), where it does not.
    with assumed("sm90"), jax.default_matmul_precision("default"):
        held = traced_tile(objective, (4096, 65536), fused=False, itemsize=4, stored=stored)
    assert held == (4 + parts) * 1024 * 4096


class RoundedAbove(CausalTransformer):
    """A user's decoder whose final states round to bf16 for a microbatch of `rounded_rows` rows or more, so
    the product its head takes is its split's (`compute` stated by none)."""

    rounded_rows: int = 0

    def hidden_states(self, tokens, **kwargs):
        states = super().hidden_states(tokens, **kwargs)
        return states.astype(jnp.bfloat16) if states.shape[0] >= self.rounded_rows else states


def test_a_jump_prices_each_splits_head_tile_by_the_product_that_splits_step_takes():
    """A search whose start, a decoder that states no compute dtype and rounds its final states to bf16 for
    four rows or more (`RoundedAbove`), on an H100 at JAX's default precision, missed at a split of one with
    its schedule read (the whole logits of its head its peak), its steps lowered at splits of one and two:
    the whole batch's trace took the bf16 algorithm, the split of two's the exact float32 product, whose tile
    holds the cotangent's bf16 parts. Short by what the unfused tile frees at two priced by the whole
    batch's product, the jump prices each place at each split by the product that split's own step takes
    (`FitSearch.tiled`): it frees what that prices, and the tile at two, priced so, does not clear it (train
    1582: priced at two by the split of one's product, the tile was read as clearing it). A decoder past a
    nonlinear head transform scores its exact logits, no table: its trace states no product."""
    from types import SimpleNamespace

    from test_miss_driven_rungs import scripted_search

    from dew.nn.kernels.generation import assumed
    from dew.objectives.lm import LMObjective
    from dew.training.memory import MemoryMiss

    def objective(model):
        return LMObjective(model, seq_len=8, head_chunks=16)

    rounding = objective(RoundedAbove(vocab_size=65536, emb_features=8, num_layers=1, num_heads=1,
                                      mlp_features=16, max_seq_len=8, rounded_rows=4))
    transformed = objective(CausalTransformer(vocab_size=65536, emb_features=8, num_layers=1, num_heads=1,
                                              mlp_features=16, max_seq_len=8, head_transform="gelu"))
    with assumed("sm90"), jax.default_matmul_precision("default"):
        whole, halves = (traced_product(rounding, rows=rows) for rows in (4, 2))
        assert traced_product(transformed) is None
    assert whole is jax.lax.DotAlgorithmPreset.BF16_BF16_F32 and halves is jax.lax.Precision.HIGHEST
    search = scripted_search(lambda mine: [mine])
    search.objective = rounding
    at, start, splits = search.rung(), search.rung_now(), [1, 2]
    for split, product in zip(splits, (whole, halves), strict=True):
        search.lowered[(split, at)] = SimpleNamespace(head_product=product,
                                                      prepared=SimpleNamespace(compute=None))
    profile = LiveProfile((held(64 * 65536 * 4, 0, 3, 0, scaled=True, op_name=HEAD, names=(WHOLE_LOGITS,),
                                shape=(64, 65536)),))
    search.live[(at, 1)] = LiveSet(0, 0, profile=profile)
    ladder = search.ladder(start, narrow=False, ns_group=None, remat_set=search.remat_set,
                           defaults=search.own_defaults())
    places = search.placed(start, [rung for rungs in ladder for rung in rungs], search.copies)
    [tile] = [place for place in places if place.tile is not None and not place.fused][:1]

    def freed(place: Rung, split: int, product_of: int) -> int | None:
        return priced(place, start, profile, 0, search.tiled(search.lowered[(product_of, at)]), split)

    optimistic = freed(tile, 2, 1)
    assert optimistic is not None and freed(tile, 2, 2) < optimistic and freed(tile, 1, 1) < optimistic
    search.misses[(at, 1)] = MemoryMiss(1, scaled=0, shortfall=optimistic, factor=1)
    jump = search.jumped(start, narrow=False, ns_group=None, candidates=splits, begun=at)
    assert jump is None or (jump.rung, splits[jump.first]) != (tile, 2), jump
    assert jump is None or jump.freed == freed(jump.rung, splits[jump.first], splits[jump.first]), jump


def test_a_compiles_residuals_are_read_by_its_backward_where_it_holds_them():
    """Off a compile-only H100's buffer assignment, a tanh chain's gradient: some forward value is a
    residual, its backward reading it; each of its reads is placed in its trace within its interval, its
    forward's last before its backward's, so a rung recomputing it holds it through that read alone and
    releases it before its end."""
    from test_compile_ahead import gpus

    from dew.training.live_buffers import live_intervals

    def step(x, w):
        for _ in range(3):
            x = jnp.tanh(x @ w)
        return x.sum()

    device = gpus("sm90")[0]
    placed = jax.sharding.make_single_device_sharding(device)
    tile = jax.ShapeDtypeStruct((256, 256), jnp.float32, sharding=placed)
    compiled = jax.jit(jax.grad(step, argnums=(0, 1))).lower(tile, tile).compile()
    profile = LiveProfile.of(live_intervals(compiled), frozenset())
    assert profile is not None
    residuals = [buffer for buffer in profile.held if buffer.residual]
    assert residuals
    for buffer in residuals:
        assert buffer.until is not None and buffer.start < buffer.until <= buffer.end, buffer
    # Its forward's reads decoded off the assignment and placed: each residual released before its end, held
    # through its forward's last read alone, which a next layer's product of no event in its trace reads
    # just before the trace's next buffer (train 1497's F2's review: placed at that buffer, held a
    # position past the read).
    assert all(buffer.until < buffer.end for buffer in residuals)


def test_a_searchs_places_hold_each_rungs_copy_free_form_beside_it():
    """The places a search reads past a start reading narrow copies, the jump's and the frontier's alike
    (`FitSearch.placed`): its copy-only release, then each rung of the ladder and its form without the
    copies beside it, so a plan the jump admits copy-free (a tiled head without its copies) is one the
    frontier lists lighter rungs below (train 1409: the frontier's order held the start's release alone, a
    copy-free tile in none of it, its frontier then empty). A start reading none places its rungs alone, and
    a step that reads no copies at all each rung once, as it stands (row 14129: each priced twice)."""
    tile = rung(tile=(16, 128))
    assert FitSearch.placed(START, [tile]) == [rung(narrow=False), tile, rung(tile=(16, 128), narrow=False)]
    copy_free = rung(tile=(16, 128), narrow=False)
    assert FitSearch.placed(rung(narrow=False), [copy_free]) == [copy_free]
    assert FitSearch.placed(START, [tile], copies=False) == [tile]


def test_a_custom_step_reads_no_narrow_copies():
    """A narrow rung's step reads narrow copies only where the trainer composes it: a custom step traces no
    loss to read its casts from, so its narrow rung and its copy-free form are one program, which a
    frontier reads once (`copies_narrow`; train 1437), as it does a scaled loss's and DiLoCo's."""
    from types import SimpleNamespace

    from dew.nn.kernels.generation import chosen
    from dew.training._candidates import copies_narrow

    state = SimpleNamespace(variables={"params": {}})
    built = SimpleNamespace(step=None, dynamic_scale=False, diloco=None)
    with chosen(narrow_copies="on"):
        assert copies_narrow(built, state)
        custom = SimpleNamespace(**{**vars(built), "step": lambda objective, optimizer: None})
        assert not copies_narrow(custom, state)
        assert not copies_narrow(SimpleNamespace(**{**vars(built), "dynamic_scale": True}), state)


def test_a_rungs_stacks_are_parted_at_once_only_where_its_peak_holds_the_update():
    """A rung that missed by 47 within what its joined stacks hold by count (60) is asked parted at once only
    where its peak holds as much of the update's own values (`LiveSet.updating`: neither its forward's nor
    its backward's), the stacks' phase; a peak of its layers' residuals and their gradients holds none, so
    its parting waits for the climb's end, as it does where the peak's largest value states no op (row
    12463: a 4B cold start parted against a residual peak; its review)."""
    from dew.training.planning import Parting, Rung

    rung = Rung((), None, fused=False, xla_defaults=False, narrow=True)
    residual = LiveSet(0, 0, ((40, FORWARD, ("mlp",)), (30, BACKWARD, ())))
    updating = LiveSet(0, 0, ((20, BACKWARD, ()), (50, f"jit(step)/{UPDATE_SCOPE}/dot_general", ())))
    # A value no op states is of no phase known, the update's none.
    unknown = LiveSet(0, 0, ((80, "", ()), (10, f"jit(step)/{UPDATE_SCOPE}/dot_general", ())))
    assert residual.updating() == 0 and updating.updating() == 50 and unknown.updating() == 10
    assert Parting(60, lambda verdict: [verdict]).after(rung, 47, unknown.updating()) is None
    assert Parting(60, lambda verdict: [verdict]).after(rung, 47, residual.updating()) is None
    parted = Parting(60, lambda verdict: [verdict]).after(rung, 47, updating.updating())
    assert parted is not None and parted.ns_group == 1


def test_a_rungs_miss_and_its_update_bytes_are_read_in_a_devices_bytes():
    """A search on an allocator whose temporaries count twice (factor 2) reads a rung's miss of 80 as a
    device's 40 and its peak's update values as the live set states them, 60, unhalved: a joined rung its
    stacks' 60 cover is parted at once (review: the update's bytes halved to 30 deferred it)."""
    from types import SimpleNamespace

    from test_miss_driven_rungs import scripted_search

    from dew.training.memory import MemoryMiss
    from dew.training.planning import Parting

    search = scripted_search(lambda mine: [mine])
    search.factor = 2
    at = search.rung()
    search.probes.append(SimpleNamespace(split=1, rung=search.current()))
    search.misses[(at, 1)] = MemoryMiss(1, scaled=0, shortfall=80, factor=2)
    search.live[(at, 1)] = LiveSet(0, 0, ((60, f"jit(step)/{UPDATE_SCOPE}/dot_general", ()),))
    assert search.missed_with_update(at) == (40, 60)
    parted = Parting(60, lambda verdict: [verdict]).after(
        Rung((), None, fused=False, xla_defaults=False, narrow=True), *search.missed_with_update(at))
    assert parted is not None and parted.ns_group == 1

