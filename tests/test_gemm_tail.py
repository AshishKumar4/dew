"""A dense product's balanced tail (`templates.tail`): its ranges over the programs, split alike over fewer
ranges than programs where that prices least (`tail._partitions`), each program's whole waves its own."""

import jax.numpy as jnp

from dew.nn.kernels import generation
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
    """On a GH200's 66 cluster pairs (sm90), the two multi-wave kernel gradients M-NG-87 timed with their
    tails split alike (Qwen3.5-4B's up projection's at 8192 tokens into fp32, its 30 tail tiles in two,
    and Qwen3-32B's query-key-value one's, its 8 in eight; 5.4% and 4.1% faster than their last waves walked)
    take that tail past the cluster rule (`pricing.dense_tail`), every tail tile's depth walked once over
    its parts; the same geometry as a product, or one not plain (summed exactly, or its rows rewritten by a
    prologue), or another multi-wave kernel gradient
    (Qwen3.5-4B's down projection's, 5 waves and 30 tiles) takes none, the rule standing until the tail's
    price meets its time."""
    tile = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, cluster=2, family="wgmma")
    with generation.assumed("sm90"):
        target = generation.gpu_target()

        def decided(extents, *, gradient=True, plain=True):
            return pricing.dense_tail(tile, jnp.bfloat16, extents, (2, 2), target, 132, stored=4,
                                      gradient=gradient, plain=plain)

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
        assert decided((9216, 2560, 8192)) is None
