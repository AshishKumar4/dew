"""A recurrent mixer over documents that continue another (`dew.layout.Forks`: a request's questions over one
state, a prompt's completions, a tree's candidates) against each document's own row: its chain of ancestors
and itself (row 1506)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from model_support import float64_twin, under_kernels
from reference_error import assert_as_exact, dew_path, widened

from dew.layout import Forks, coordinates
from dew.nn.inputs import AttentionMetadata, MixerCall

LAYOUTS = {
    # Two requests, their documents numbered out of their order in the row: id 2 a shared part of 5 that
    # ids 3 and 1 continue, then id 5 a shared part of one token, shorter than a conv's history, that id 4
    # continues; two padding slots.
    "permuted": ([(2, 5), (3, 3), (1, 2), (5, 1), (4, 3)], [2, 0, 2, 5, 0], 2),
    # One token a document and no padding: as many documents as the row has slots, three shared parts of
    # one token each continued by one of one token, in turn.
    "one token each": ([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1)], [0, 1, 0, 3, 0, 5], 0),
    # A chain three deep, a tree's: id 1 of 3, id 2 of one token continuing it, ids 3 and 4 continuing id 2,
    # id 5 continuing id 3: a conv's history reaches through a short parent into its grandparent.
    "tree": ([(1, 3), (2, 1), (3, 2), (4, 1), (5, 2)], [0, 1, 2, 2, 3], 1),
}
"""Each layout's documents in the row's order (id, length), each id's parent id (0 for none), padding."""

FORKED_SEEDS = 8
"""Check 1's declared seeds for each user's outputs over forks against each document's own row: every user's,
in every layout, sized 8 by `seeds_for` on armada. Each user's gradients declare their own
(`gradient_seeds`), a fact of its arithmetic and layout."""

FORKED_ROWS = 8
"""The rows a draw lays its layout out in, each its own draw: a parameter's gradient sums over every row's
tokens, where over the one-token layout's six alone Mamba-2's `A_log` was left unresolved over 160 seeds,
its draws' log ratios spread 0.71 (check 1 asks for larger inputs there, not more seeds)."""


def assert_forks_as_own_rows(module, variables, width: int, layout: str, label: str, *, gradient_seeds: int,
                             rows: int = FORKED_ROWS, positioned: bool = False, **kernels: str) -> None:
    """`module` over `rows` rows `LAYOUTS[layout]` lays out gives each document's tokens, and the gradients
    of a drawn cotangent on them with respect to the row and the parameters, what its own row of its chain of
    ancestors and itself gives (check 1, its outputs at `FORKED_SEEDS` and its gradients at the user's own
    `gradient_seeds` for the layout); padding comes back zero. Where `positioned`, each forked token is at
    its place along its chain, as its own row places it (what a positional layer, attention's rotation,
    reads). Only the forked arm runs the named kernels. The independent rows and their float64 twin choose
    their own arithmetic."""
    placed, enters, padding = LAYOUTS[layout]
    documents = np.concatenate([*(np.full(length, number, np.int32) for number, length in placed),
                                np.zeros(padding, np.int32)])
    valid = documents > 0
    laid = np.tile(documents, (rows, 1))
    parents = np.asarray([enters] * rows, np.int32)
    forks = Forks(jnp.asarray(parents), depth=Forks.depth_of(parents), held=Forks.held_of(parents))
    begins = dict(zip((number for number, _ in placed), np.cumsum([0, *(length for _, length in placed)]),
                      strict=False))
    lengths = dict(placed)

    def draw(seed):
        rng = np.random.default_rng(seed)
        hidden = rng.normal(size=(rows, len(documents), width))
        return (jnp.asarray(hidden, jnp.float32), jnp.asarray(rng.normal(size=hidden.shape), jnp.float32))

    @under_kernels(**kernels)
    def forked(params, hidden):
        return module.apply({**variables, "params": params}, hidden, call)

    # Each document's own row, its chain of ancestors before it, every one a row of one call padded at its
    # end: a token's output and hidden gradient its own row's, and a parameter's gradient one reduction over
    # every document's tokens, as the forked arm's is. Each document's own call's put the one-token layout's
    # parameter gradients a sum of six reductions against the forked arm's one, its order, not the
    # documents', in the ratio (Kimi delta attention's `o_norm` weight 1.6 times over 32 rows of it).
    def chain(number):
        above = []
        while enters[number - 1]:
            number = enters[number - 1]
            above.append(number)
        return above[::-1]

    shared_of = {number: sum(lengths[above] for above in chain(number)) for number, _ in placed}
    places = np.concatenate([*(shared_of[number] + np.arange(length) for number, length in placed),
                             np.zeros(padding, np.int64)]).astype(np.int32)
    tokens = coordinates(valid=jnp.asarray(laid > 0), segments=jnp.asarray(laid), max_segments=len(enters),
                         positions=jnp.asarray(np.tile(places, (rows, 1))) if positioned else None)
    call = MixerCall(AttentionMetadata(coordinates=dataclasses.replace(tokens, forks=forks)))
    longest = max(shared_of[number] + length for number, length in placed)
    owned = np.arange(longest)[None, :] < np.asarray([[shared_of[n] + length] for n, length in placed])
    owned = np.repeat(owned, rows, axis=0)
    own_rows = MixerCall(AttentionMetadata(coordinates=coordinates(
        valid=jnp.asarray(owned), segments=jnp.asarray(owned.astype(np.int32)))))

    def apart(params, hidden, *, model=module, collections=variables):
        chains = []
        for number, length in placed:
            pieces = [hidden[:, begins[above]:begins[above] + lengths[above]] for above in chain(number)]
            row = jnp.concatenate([*pieces, hidden[:, begins[number]:begins[number] + length]], axis=1)
            chains.append(jnp.pad(row, ((0, 0), (0, longest - row.shape[1]), (0, 0))))
        found = model.apply({**collections, "params": params}, jnp.concatenate(chains, axis=0), own_rows)
        out = jnp.zeros_like(hidden)
        for index, (number, length) in enumerate(placed):
            row = found[index * rows:(index + 1) * rows]
            out = out.at[:, begins[number]:begins[number] + length].set(
                row[:, shared_of[number]:shared_of[number] + length])
        return out

    def outputs(run, parameters=variables["params"]):
        return jax.jit(lambda hidden, _: run(parameters, hidden))

    def gradients(run, parameters=variables["params"]):
        def grads(hidden, cotangent):
            params, laid = jax.grad(lambda params, laid: jnp.sum(run(params, laid) * cotangent),
                                    argnums=(0, 1))(parameters, hidden)
            return {"params": params, "hidden": laid}
        return jax.jit(grads)

    # The module's explicit dtype and closed-over parameters otherwise stay fp32 when the gate widens
    # only the drawn hidden states; parameter gradients also keep their parameters' dtype.
    wide, wide_variables = float64_twin(module), widened(variables)

    def truth(params, hidden):
        return apart(params, hidden, model=wide, collections=wide_variables)

    assert_as_exact(outputs(forked), dew_path(outputs(apart)), draw, f"{label}, {layout}", seeds=FORKED_SEEDS,
                    truth_fn=outputs(truth, wide_variables["params"]))
    assert_as_exact(gradients(forked), dew_path(gradients(apart)), draw, f"{label}'s gradients, {layout}",
                    seeds=gradient_seeds, truth_fn=gradients(truth, wide_variables["params"]))
    assert not np.any(np.asarray(outputs(forked)(*draw(0)))[:, ~valid])
