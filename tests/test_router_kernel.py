"""The MoE router's fused kernel (`dew.nn.kernels.router`, row 14176): a softmax router's choice and weights
in one Mosaic GPU launch, as `moe.Router` takes it where its selector or a block names it. Its routing on
par with XLA's router (the matrix's cases, interpreted as their GPUs), its ties broken as XLA's top-k breaks
them, its refusal of a router that chooses or weighs otherwise, and its one launch compiled for an H100 and
an A100 without a spill."""

import contextlib

import numpy as np
from generation_support import interprets

from dew.nn.kernels import generation
from dew.nn.moe import Router

INTERPRETED = interprets()
"""The kernel interprets off a GPU, as an H100."""


def routed(module: Router, variables, x, kernel: str):
    """`module`'s weights and experts for `x` with the router choice named `kernel`, interpreted off a GPU as
    an H100, and the routes the call took."""
    assumed = generation.assumed("sm90", interpreted=True) if INTERPRETED else contextlib.nullcontext()
    with assumed, generation.chosen(router=kernel), generation.routes() as found:
        weights, indices = module.apply(variables, x)
    return np.asarray(weights), np.asarray(indices), {(route.choice, route.kernel) for route in found}


TIES = {
    "among equal best logits": (8, 3, [0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 0.0, 0.0], [1, 2, 4]),
    "among every expert": (128, 8, [0.25] * 128, list(range(8))),
    "among scores past zero": (60, 8, [0.0, 0.0, 0.0] + [-1e4] * 57, list(range(8))),
}
"""Logits of one token over its experts, its top-k and the experts XLA's top-k gives it, lower first among
equals: three equal best logits; every expert tied; and three experts holding every score's mass, the others'
underflowing to zero beside the padding the kernel adds past 60 experts, which scores zero too."""


REFUSED = {
    "a balancing bias": {"expert_bias": True},
    "sigmoid scores": {"score_function": "sigmoid"},
    "expert groups": {"expert_groups": 2},
    "a floor on the renormalization": {"weight_sum_min": 0.5},
}
"""A router's fields, each one changed from a softmax router's, that choose or weigh otherwise than its top-k
over its own scores."""


