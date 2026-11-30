"""A dense product's balanced tail (`templates.tail`): its ranges over the programs, split alike over fewer
ranges than programs where that prices least (`tail._partitions`), each program's whole waves its own."""

import dataclasses

import jax
import jax.numpy as jnp

from dew.nn.kernels import generation, grouped_matmul
from dew.nn.kernels.templates import tail as tail_of
from dew.nn.kernels.templates.gemm import pricing, tiling


def test_a_tail_split_over_fewer_ranges_than_programs_leaves_each_its_whole_waves():
    """A balanced tail whose tiles' depth is split alike over fewer ranges than the launch's programs
    (`tail._partitions`): every program's whole-wave tile is its own, fixed up by it alone (its gathered
    programs one: the native epilogue stores it), and the programs past the ranges walk no tail step."""
    programs, steps, tiles = 8, 4, 11
    split = tail_of.Tail(waves=1, iterations=3 * steps, partitions=6, steps=steps)
    for program in range(programs):
        tile, start, count, (first, gathered, _) = split.segment((0, program), programs, tiles)
        assert (int(tile), int(start), int(count)) == (program, 0, steps)
        assert (int(first), int(gathered)) == (program, program + 1)
        if program >= split.partitions:
            assert int(split.segment((1, program), programs, tiles)[2]) == 0


def test_a_cluster_launch_takes_a_multi_wave_tail_where_a_receipt_timed_it_alone():
    """On a GH200's 66 cluster pairs, the two multi-wave kernel gradients M-NG-87 timed with their tails
    split alike (Qwen3.5-4B's up projection's at 8192 tokens into fp32, its 30 tail tiles in two, and
    Qwen3-32B's query-key-value one's, its 8 in eight; 5.4% and 4.1% faster than their last waves walked)
    take that tail past the cluster rule (`pricing.dense_tail`), every tail tile's depth walked once over
    its parts; the same launch as a product, or not plain (summed exactly, or its rows rewritten by a
    prologue), on an H100 of as many multiprocessors, at another staging of its output, at a width aligned
    to the receipt's (9,215 called), or another multi-wave kernel gradient (Qwen3.5-4B's down projection's)
    takes none, the rule standing until the tail's price meets its time (train 1540's review F1-F2)."""
    tile = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, cluster=2, family="wgmma")
    gh200 = generation.built_target("sm90", device_kind="NVIDIA GH200 480GB")

    def decided(extents, *, target=gh200, tiles=tile, gradient=True, plain=True, called=None):
        with generation.assumed(target):
            return pricing.dense_tail(tiles, jnp.bfloat16, extents, (2, 2), target, 132, stored=4,
                                      gradient=gradient, plain=plain, called=called)

    for extents, waves, tiles, parts in (((2560, 9216, 8192), 5, 30, 2), ((5120, 10240, 8192), 12, 8, 8)):
        tail = decided(extents)
        assert (tail.waves, tail.tiles, tail.partitions) == (waves, tiles, tiles * parts), tail
        walked: dict[tuple[int, int], int] = {}
        lengths = set()
        for program in range(66):
            for segment in range(tail.waves, tail.segments):
                at, start, count, _ = tail.segment((segment, program), 66, 66 * waves + tiles)
                lengths |= {int(count)} - {0}
                for step in range(int(start), int(start) + int(count)):
                    walked[int(at), step] = walked.get((int(at), step), 0) + 1
        assert lengths == {128 // parts}, (extents, lengths)
        expected = {(66 * waves + at, step): 1 for at in range(tiles) for step in range(128)}
        assert walked == expected, extents
        assert decided(extents, gradient=False) is None and decided(extents, plain=False) is None, extents
        assert decided(extents, target=generation.gpu_target("sm90")) is None, extents
        assert decided(extents, tiles=dataclasses.replace(tile, staging=(64, 1))) is None, extents
    narrowed = decided((2560, 9216, 8192), called=(2560, 9215, 8192))
    assert narrowed is None, narrowed
    # Through the planner: a width of 9,215 runs aligned to 9,216, its tail matched on the 9,215 it called.
    launch, sizes = grouped_matmul.MosaicTgmm(), jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed(gh200):
        for width, takes in ((9216, True), (9215, False)):
            bound = launch.bind(jax.ShapeDtypeStruct((8192, 2560), jnp.bfloat16),
                                jax.ShapeDtypeStruct((8192, width), jnp.bfloat16), sizes, out_dtype="float32",
                                interpret=False, dense=True)
            assert launch.balanced(bound, tile, gh200) is takes, width
    untimed = decided((9216, 2560, 8192))
    assert untimed is None, untimed


def test_a_kernel_gradients_launch_states_its_timed_tail_at_the_width_it_was_called_at(monkeypatch):
    """The launch a GH200's Qwen3.5-4B up-projection kernel gradient emits (`MosaicTgmm._fwd`) states the
    tail its receipt timed, 60 partitions over its 30 tail tiles and the workspace they sum through, at its
    9,216 columns, and none at 9,215, which runs aligned to 9,216: its statement is read from the call as
    called, not as padded (train 1544's review F1)."""
    from dew.nn.kernels.templates.gemm import mosaic_gpu

    tile = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, cluster=2, family="wgmma")
    gh200 = generation.built_target("sm90", device_kind="NVIDIA GH200 480GB")
    stated = []

    def launched(tokens, cotangent, sizes, **options):
        stated.append(options["balanced"])
        return jnp.zeros((1, tokens.shape[1], cotangent.shape[1]), jnp.float32)

    monkeypatch.setattr(mosaic_gpu, "tgmm", launched)
    launch = grouped_matmul.MosaicTgmm()
    with generation.assumed(gh200):
        for width in (9216, 9215):
            jax.eval_shape(lambda tokens, cotangent: launch._fwd(
                tokens, cotangent, jnp.asarray([8192], jnp.int32), out_dtype="float32", interpret=False,
                dense=True, config=tile), jax.ShapeDtypeStruct((8192, 2560), jnp.bfloat16),
                jax.ShapeDtypeStruct((8192, width), jnp.bfloat16))
    timed, untimed = stated
    assert (timed.tiles, timed.partitions) == (30, 60), timed
    family = pricing.family_of(tile, jnp.bfloat16, gh200)
    # Its workspace: a slot each of its 66 pairs' programs and one each of its 30 tail tiles.
    assert pricing.tail_workspace(tile, family, 132, timed) == (2, 66 + 30, 2, 64, 256), timed
    assert untimed is False, untimed

